#!/usr/bin/env python3
"""IMX500 head detection with centroid/ByteTrack tracking and line-crossing counts."""

import asyncio
import argparse
import atexit
from contextlib import closing
import json
import math
import os
import re
import signal
import sqlite3
import sys
import threading
import time
import urllib.error
import urllib.request
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from functools import lru_cache
from pathlib import Path
from types import SimpleNamespace
from uuid import UUID

import cv2
import numpy as np
import importlib

from picamera2 import MappedArray, Picamera2
from picamera2.devices import IMX500
from picamera2.devices.imx500 import NetworkIntrinsics, postprocess_nanodet_detection


last_detections = []
last_results = None


class Detection:
    def __init__(self, coords, category, conf, metadata):
        """Create a Detection object, recording the bounding box, category and confidence."""
        self.category = category
        self.conf = conf
        self.box = imx500.convert_inference_coords(coords, metadata, picam2)
        self.track_id = None
        self.inside_zone = False


@dataclass
class Track:
    track_id: int
    center: tuple
    inside_zone: bool
    missed: int = 0
    previous_center: tuple = None
    line_side: int = 0
    box: tuple = None


def line_side(point, line):
    (x1, y1), (x2, y2) = line
    cross = (x2 - x1) * (point[1] - y1) - (y2 - y1) * (point[0] - x1)
    if abs(cross) < 1e-9:
        return 0
    return int(math.copysign(1.0, cross))


def count_crossing(track_id, previous, current, database, entries, exits, counted_track_ids):
    if track_id in counted_track_ids:
        return entries, exits

    counting = counting_config
    line = np.asarray(counting["line"])
    previous_side = line_side(previous, line)
    current_side = line_side(current, line)
    if previous_side == 0 or current_side == 0 or previous_side == current_side:
        return entries, exits

    mode = counting["mode"]
    entry_direction = counting["entry_direction"]
    direction = "positive" if current_side > previous_side else "negative"
    if mode == "entry_only" and direction != entry_direction:
        return entries, exits

    event_type = "entry" if direction == entry_direction else "exit"
    if mode == "entry_only" and event_type != "entry":
        return entries, exits
    if event_type == "entry":
        entries += 1
    else:
        exits += 1
    database.record_count_event(track_id, event_type)
    counted_track_ids.add(track_id)
    return entries, exits


class CentroidTracker:
    def __init__(self, max_disappeared, max_distance, database):
        self.max_disappeared = max_disappeared
        self.max_distance = max_distance
        self.database = database
        self.tracks = {}
        self.next_id = 1
        self.entries = 0
        self.exits = 0
        self.counted_track_ids = set()

    def update(self, detections):
        for track in self.tracks.values():
            track.missed += 1

        candidates = []
        for track_id, track in self.tracks.items():
            for index, detection in enumerate(detections):
                x, y, width, height = detection.box
                center = (x + width / 2, y + height / 2)
                distance = math.dist(track.center, center)
                if distance <= self.max_distance:
                    candidates.append((distance, track_id, index, center))

        matched_tracks = set()
        matched_detections = set()
        for _, track_id, index, center in sorted(candidates):
            if track_id in matched_tracks or index in matched_detections:
                continue
            track = self.tracks[track_id]
            detection = detections[index]
            if center_in_zone(center, polygon):
                self.entries, self.exits = count_crossing(
                    track_id,
                    track.center,
                    center,
                    self.database,
                    self.entries,
                    self.exits,
                    self.counted_track_ids,
                )
            track.previous_center = track.center
            track.center = center
            track.inside_zone = center_in_zone(center, polygon)
            track.missed = 0
            detection.track_id = track_id
            detection.inside_zone = track.inside_zone
            matched_tracks.add(track_id)
            matched_detections.add(index)

        for index, detection in enumerate(detections):
            if index in matched_detections:
                continue
            x, y, width, height = detection.box
            center = (x + width / 2, y + height / 2)
            inside = center_in_zone(center, polygon)
            if not inside:
                continue
            track_id = self.next_id
            self.tracks[track_id] = Track(track_id, center, True)
            detection.track_id = track_id
            detection.inside_zone = True
            self.next_id += 1

        expired = [
            track_id
            for track_id, track in self.tracks.items()
            if track.missed > self.max_disappeared
        ]
        for track_id in expired:
            del self.tracks[track_id]

        return [
            detection
            for detection in detections
            if getattr(detection, "inside_zone", False) and getattr(detection, "track_id", None) is not None
        ]


class ByteTrackDetections:
    def __init__(self, conf, xywh, cls):
        self.conf = np.asarray(conf, dtype=np.float32)
        self.xywh = np.asarray(xywh, dtype=np.float32)
        self.cls = np.asarray(cls)

    def __len__(self):
        return len(self.conf)

    def __getitem__(self, mask):
        return ByteTrackDetections(
            self.conf[mask],
            self.xywh[mask],
            self.cls[mask],
        )


class ByteTrackLite:
    """Adapter around the installed Ultralytics BYTETracker."""

    def __init__(
        self,
        database,
        track_high_thresh,
        track_low_thresh,
        new_track_thresh,
        track_buffer,
        match_thresh,
        fuse_score,
    ):
        try:
            byte_tracker_module = importlib.import_module(
                "ultralytics.trackers.byte_tracker"
            )
        except ImportError as exc:
            fallback_packages = (
                Path("/home/admin/imx_export_code/.venv/lib/python3.11/site-packages")
            )
            if fallback_packages.is_dir():
                sys.path.insert(0, str(fallback_packages))
                try:
                    byte_tracker_module = importlib.import_module(
                        "ultralytics.trackers.byte_tracker"
                    )
                except ImportError as fallback_exc:
                    raise RuntimeError(
                        "Ultralytics BYTETracker is unavailable. Install Ultralytics "
                        "in the script's Python environment."
                    ) from fallback_exc
            else:
                raise RuntimeError(
                    "Ultralytics BYTETracker is unavailable. Install Ultralytics "
                    "in the script's Python environment."
                ) from exc
        byte_tracker_class = getattr(byte_tracker_module, "BYTETracker")
        args = SimpleNamespace(
            track_high_thresh=track_high_thresh,
            track_low_thresh=track_low_thresh,
            new_track_thresh=new_track_thresh,
            track_buffer=track_buffer,
            match_thresh=match_thresh,
            fuse_score=fuse_score,
        )
        self.tracker = byte_tracker_class(args)
        self.database = database
        self.tracks = {}
        self.entries = 0
        self.exits = 0
        self.counted_track_ids = set()

    def update(self, detections):
        inside_detections = []
        for detection in detections:
            x, y, width, height = detection.box
            center = (x + width / 2, y + height / 2)
            if center_in_zone(center, polygon):
                inside_detections.append(detection)

        if not inside_detections:
            tracked = self.tracker.update(
                ByteTrackDetections(
                    np.empty((0,), dtype=np.float32),
                    np.empty((0, 4), dtype=np.float32),
                    np.empty((0,), dtype=np.int32),
                )
            )
            tracked_ids = set()
        else:
            xyxy = np.asarray(
                [(*detection.box[:2], detection.box[0] + detection.box[2],
                  detection.box[1] + detection.box[3]) for detection in inside_detections],
                dtype=np.float32,
            )
            x1, y1, x2, y2 = xyxy.T
            xywh = np.column_stack(((x1 + x2) / 2, (y1 + y2) / 2, x2 - x1, y2 - y1))
            conf = np.asarray([float(detection.conf) for detection in inside_detections], dtype=np.float32)
            cls = np.asarray([int(detection.category) for detection in inside_detections], dtype=np.int32)
            tracked = self.tracker.update(
                ByteTrackDetections(conf, xywh, cls)
            )
            tracked_ids = set()

        for row in tracked:
            x1, y1, x2, y2, track_id, confidence, class_id, detection_index = row
            track_id = int(track_id)
            tracked_ids.add(track_id)
            center = ((float(x1) + float(x2)) / 2, (float(y1) + float(y2)) / 2)
            box = (
                int(x1),
                int(y1),
                int(x2 - x1),
                int(y2 - y1),
            )
            previous = self.tracks.get(track_id)
            if previous is None:
                self.tracks[track_id] = Track(
                    track_id,
                    center,
                    True,
                    missed=0,
                    previous_center=center,
                    box=box,
                )
            else:
                self.entries, self.exits = count_crossing(
                    track_id,
                    previous.center,
                    center,
                    self.database,
                    self.entries,
                    self.exits,
                    self.counted_track_ids,
                )
                previous.previous_center = previous.center
                previous.center = center
                previous.inside_zone = True
                previous.missed = 0
                previous.box = box

            detection_index = int(detection_index)
            if 0 <= detection_index < len(inside_detections):
                detection = inside_detections[detection_index]
                detection.track_id = track_id
                detection.inside_zone = True
                detection.box = box

        for track_id, track in list(self.tracks.items()):
            if track_id not in tracked_ids:
                track.missed += 1
                if track.missed > self.tracker.max_frames_lost:
                    del self.tracks[track_id]

        return [
            detection
            for detection in inside_detections
            if getattr(detection, "inside_zone", False)
            and getattr(detection, "track_id", None) is not None
        ]


class CountingDatabase:
    def __init__(self, path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with closing(self._connect()) as connection, connection:
            connection.executescript(
                """
                CREATE TABLE IF NOT EXISTS counting_events (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    track_id INTEGER NOT NULL,
                    event_type TEXT NOT NULL CHECK (event_type IN ('entry', 'exit')),
                    event_timestamp TEXT NOT NULL,
                    uploaded_at TEXT
                );
                CREATE INDEX IF NOT EXISTS idx_counting_events_timestamp
                    ON counting_events(event_timestamp);
                CREATE TABLE IF NOT EXISTS staff_attendance (
                    attendance_date TEXT NOT NULL,
                    ble_identifier TEXT NOT NULL,
                    staff_name TEXT NOT NULL,
                    age INTEGER NOT NULL,
                    entry_time TEXT,
                    exit_time TEXT,
                    PRIMARY KEY (attendance_date, ble_identifier)
                );
                CREATE TABLE IF NOT EXISTS counting_snapshots (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    snapshot_timestamp TEXT NOT NULL,
                    count_mode TEXT NOT NULL,
                    entry_count INTEGER NOT NULL,
                    exit_count INTEGER NOT NULL,
                    reason TEXT NOT NULL
                );
                """
            )
            event_columns = {
                row[1] for row in connection.execute("PRAGMA table_info(counting_events)")
            }
            if "uploaded_at" not in event_columns:
                connection.execute("ALTER TABLE counting_events ADD COLUMN uploaded_at TEXT")
            connection.execute(
                """
                CREATE INDEX IF NOT EXISTS idx_counting_events_pending
                    ON counting_events(event_timestamp, id)
                    WHERE uploaded_at IS NULL
                """
            )

    def _connect(self):
        connection = sqlite3.connect(self.path, timeout=10)
        connection.execute("PRAGMA busy_timeout = 10000")
        return connection

    def record_count_event(self, track_id, event_type):
        occurred_at = datetime.now().astimezone()
        with closing(self._connect()) as connection, connection:
            connection.execute(
                """
                INSERT INTO counting_events (track_id, event_type, event_timestamp)
                VALUES (?, ?, ?)
                """,
                (track_id, event_type, occurred_at.isoformat(timespec="seconds")),
            )

    def unsent_count_events(self):
        with closing(self._connect()) as connection:
            return connection.execute(
                """
                SELECT id, event_type, event_timestamp
                FROM counting_events
                WHERE uploaded_at IS NULL
                    AND datetime(event_timestamp) >= datetime('now', '-7 days')
                ORDER BY event_timestamp, id
                """
            ).fetchall()

    def mark_count_events_uploaded(self, event_ids):
        if not event_ids:
            return
        uploaded_at = datetime.now(timezone.utc).isoformat(timespec="seconds")
        with closing(self._connect()) as connection, connection:
            connection.executemany(
                "UPDATE counting_events SET uploaded_at = ? WHERE id = ?",
                [(uploaded_at, event_id) for event_id in event_ids],
            )

    def record_count_snapshot(self, entries, exits, mode, reason):
        occurred_at = datetime.now().astimezone()
        with closing(self._connect()) as connection, connection:
            connection.execute(
                """
                INSERT INTO counting_snapshots (
                    snapshot_timestamp, count_mode, entry_count, exit_count, reason
                )
                VALUES (?, ?, ?, ?, ?)
                """,
                (
                    occurred_at.isoformat(timespec="seconds"),
                    mode,
                    entries,
                    exits,
                    reason,
                ),
            )

    def record_attendance(self, ble_identifier, staff, phase, occurred_at):
        attendance_date = occurred_at.date().isoformat()
        entry_time = occurred_at.isoformat(timespec="seconds") if phase == "entry" else None
        exit_time = occurred_at.isoformat(timespec="seconds") if phase == "exit" else None
        with closing(self._connect()) as connection, connection:
            with connection:
                existing = connection.execute(
                    """
                    SELECT entry_time, exit_time
                    FROM staff_attendance
                    WHERE attendance_date = ? AND ble_identifier = ?
                    """,
                    (attendance_date, ble_identifier),
                ).fetchone()
                existing_index = 0 if phase == "entry" else 1
                if existing is not None and existing[existing_index] is not None:
                    return False

                cursor = connection.execute(
                    """
                    INSERT INTO staff_attendance (
                        attendance_date, ble_identifier, staff_name, age, entry_time, exit_time
                    )
                    VALUES (?, ?, ?, ?, ?, ?)
                    ON CONFLICT (attendance_date, ble_identifier) DO UPDATE SET
                        staff_name = excluded.staff_name,
                        age = excluded.age,
                        entry_time = COALESCE(staff_attendance.entry_time, excluded.entry_time),
                        exit_time = COALESCE(staff_attendance.exit_time, excluded.exit_time)
                    """,
                    (
                        attendance_date,
                        ble_identifier,
                        staff["name"],
                        staff["age"],
                        entry_time,
                        exit_time,
                    ),
                )
                return cursor.rowcount == 1


def load_supabase_credentials(config, env_path):
    env_values = {}
    if env_path.is_file():
        with env_path.open("r", encoding="utf-8") as env_file:
            for line in env_file:
                line = line.strip()
                if not line or line.startswith("#"):
                    continue
                if line.startswith("export "):
                    line = line[len("export "):].lstrip()
                key, separator, value = line.partition("=")
                if separator:
                    value = value.strip()
                    if len(value) >= 2 and value[0] == value[-1] and value[0] in ("'", '"'):
                        value = value[1:-1]
                    env_values[key.strip()] = value

    configured_values = config.get("supabase_creds", {})
    credential_names = (
        "SUPABASE_URL",
        "SUPABASE_ANON_KEY",
        "DEVICE_ID",
        "DEVICE_KEY",
    )
    credentials = {
        key: os.environ.get(key) or env_values.get(key) or configured_values.get(key)
        for key in credential_names
    }
    if not all(isinstance(value, str) and value.strip() for value in credentials.values()):
        return None
    return credentials


def upload_pending_count_events(database, credentials):
    events = database.unsent_count_events()
    if not events:
        return 0

    minute_counts = {}
    for event_id, event_type, event_timestamp in events:
        occurred_at = datetime.fromisoformat(event_timestamp)
        if occurred_at.tzinfo is None:
            occurred_at = occurred_at.astimezone()
        minute = occurred_at.astimezone(timezone.utc).replace(second=0, microsecond=0)
        minute_key = minute.isoformat(timespec="seconds").replace("+00:00", "Z")
        if minute_key not in minute_counts:
            minute_counts[minute_key] = {"ids": [], "ins": 0, "outs": 0}
        bucket = minute_counts[minute_key]
        bucket["ids"].append(event_id)
        bucket["ins" if event_type == "entry" else "outs"] += 1

    endpoint = credentials["SUPABASE_URL"].rstrip("/") + "/rest/v1/rpc/ingest"
    headers = {
        "apikey": credentials["SUPABASE_ANON_KEY"],
        "Content-Type": "application/json",
    }
    minute_items = list(minute_counts.items())
    uploaded_count = 0
    for start in range(0, len(minute_items), 500):
        batch_items = minute_items[start : start + 500]
        payload = {
            "p_device": credentials["DEVICE_ID"],
            "p_key": credentials["DEVICE_KEY"],
            "p_batch": {
                "firmware": "v1.0.0",
                "footfall": [
                    {
                        "minute": minute,
                        "ins": counts["ins"],
                        "outs": counts["outs"],
                        "staff": "",
                    }
                    for minute, counts in batch_items
                ],
                "presence": [],
                "battery": [],
            },
        }
        request = urllib.request.Request(
            endpoint,
            data=json.dumps(payload).encode("utf-8"),
            headers=headers,
            method="POST",
        )
        with urllib.request.urlopen(request, timeout=10) as response:
            response.read()
        event_ids = [
            event_id
            for _, counts in batch_items
            for event_id in counts["ids"]
        ]
        database.mark_count_events_uploaded(event_ids)
        uploaded_count += len(event_ids)
    return uploaded_count


def supabase_upload_thread(database, credentials, stop_event):
    while not stop_event.is_set():
        try:
            uploaded_count = upload_pending_count_events(database, credentials)
            if uploaded_count:
                print(f"Uploaded {uploaded_count} count events to Supabase", flush=True)
        except (OSError, sqlite3.Error, ValueError, urllib.error.URLError) as exc:
            print(f"Supabase count upload failed; will retry: {exc}", file=sys.stderr, flush=True)
        stop_event.wait(60)


def parse_clock_time(value, setting_name):
    try:
        return datetime.strptime(value, "%H:%M").time()
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{setting_name} must be a 24-hour HH:MM time") from exc


def attendance_phase(now, attendance_config):
    local_now = now.astimezone()
    current_time = local_now.time().replace(tzinfo=None)
    for phase in ("entry", "exit"):
        window = attendance_config[f"{phase}_window"]
        start = parse_clock_time(window["start"], f"attendance.{phase}_window.start")
        end = parse_clock_time(window["end"], f"attendance.{phase}_window.end")
        if start <= current_time < end:
            return phase, end
    return None, None


def seconds_until_next_attendance_window(now, attendance_config):
    local_now = now.astimezone()
    current_time = local_now.time().replace(tzinfo=None)
    starts = [
        parse_clock_time(attendance_config["entry_window"]["start"], "attendance.entry_window.start"),
        parse_clock_time(attendance_config["exit_window"]["start"], "attendance.exit_window.start"),
    ]
    future_starts = [start for start in starts if start > current_time]
    if future_starts:
        next_start = min(future_starts)
        next_date = local_now.date()
    else:
        next_start = min(starts)
        next_date = local_now.date() + timedelta(days=1)
    next_datetime = datetime.combine(next_date, next_start, tzinfo=local_now.tzinfo)
    return max(1.0, (next_datetime - local_now).total_seconds())


def normalize_ble_identifier(identifier):
    if not isinstance(identifier, str):
        raise ValueError("BLE identifier must be a MAC address or UUID")
    if re.fullmatch(r"(?:[0-9A-Fa-f]{2}:){5}[0-9A-Fa-f]{2}", identifier):
        return "mac", re.sub(r"[:-]", "", identifier).lower()
    try:
        return "uuid", UUID(identifier).hex
    except ValueError as exc:
        raise ValueError(f"invalid BLE MAC address or UUID: {identifier!r}") from exc


def advertised_ble_identifiers(device, advertisement):
    identifiers = {normalize_ble_identifier(device.address)}
    advertised_uuids = set(advertisement.service_uuids)
    advertised_uuids.update(advertisement.service_data)
    for service_uuid in advertised_uuids:
        try:
            identifiers.add(normalize_ble_identifier(service_uuid))
        except ValueError:
            continue

    for company_id, payload in advertisement.manufacturer_data.items():
        if company_id == 0x004C and len(payload) >= 18 and payload[:2] == b"\x02\x15":
            identifiers.add(("uuid", payload[2:18].hex()))
    return identifiers


async def run_attendance_scanner(
    attendance_config,
    database,
    stop_event,
    scanner_class,
    scanner_error,
):
    staff_by_identifier = {
        normalize_ble_identifier(identifier): (identifier, staff)
        for identifier, staff in attendance_config["staff"].items()
    }
    scan_duration = attendance_config["scan_duration_seconds"]
    scan_interval = attendance_config["scan_interval_seconds"]
    recorded_attendance = set()

    while not stop_event.is_set():
        now = datetime.now().astimezone()
        phase, window_end = attendance_phase(now, attendance_config)
        if phase is None:
            delay = min(
                60.0,
                seconds_until_next_attendance_window(now, attendance_config),
            )
            await asyncio.sleep(delay)
            continue

        remaining_window = (
            datetime.combine(now.date(), window_end, tzinfo=now.tzinfo) - now
        ).total_seconds()
        timeout = min(scan_duration, remaining_window)
        if timeout <= 0:
            await asyncio.sleep(0.1)
            continue

        def on_advertisement(device, advertisement):
            observed_at = datetime.now().astimezone()
            observed_phase, _ = attendance_phase(observed_at, attendance_config)
            if observed_phase != phase:
                return

            for identifier in advertised_ble_identifiers(device, advertisement):
                staff_record = staff_by_identifier.get(identifier)
                record_key = (observed_at.date(), phase, identifier)
                if staff_record is None or record_key in recorded_attendance:
                    continue
                configured_identifier, staff = staff_record
                try:
                    inserted = database.record_attendance(
                        configured_identifier,
                        staff,
                        phase,
                        observed_at,
                    )
                except sqlite3.Error as exc:
                    print(
                        f"Unable to store staff {phase} attendance for "
                        f"{staff['name']}: {exc}",
                        file=sys.stderr,
                        flush=True,
                    )
                    continue
                if not inserted:
                    continue
                recorded_attendance.add(record_key)
                print(
                    f"Staff {phase} recorded: {staff['name']} "
                    f"at {observed_at.isoformat(timespec='seconds')}",
                    flush=True,
                )

        scanner = None
        started = False
        try:
            scanner = scanner_class(detection_callback=on_advertisement)
            await scanner.start()
            started = True
            await asyncio.sleep(timeout)
        except (scanner_error, OSError, RuntimeError) as exc:
            print(f"BLE attendance scan failed: {exc}", file=sys.stderr, flush=True)
        finally:
            if started and scanner is not None:
                try:
                    await scanner.stop()
                except (scanner_error, OSError, RuntimeError) as exc:
                    print(f"Unable to stop BLE attendance scanner: {exc}", file=sys.stderr, flush=True)

        await asyncio.sleep(scan_interval)


def attendance_scanner_thread(attendance_config, database, stop_event):
    try:
        from bleak import BleakScanner
        from bleak.exc import BleakError
    except ImportError as exc:
        print(
            "Bleak is required for staff attendance scanning. Install it with "
            "'python -m pip install bleak'.",
            file=sys.stderr,
            flush=True,
        )
        return

    asyncio.run(
        run_attendance_scanner(
            attendance_config,
            database,
            stop_event,
            BleakScanner,
            BleakError,
        )
    )


def center_in_zone(center, zone):
    return cv2.pointPolygonTest(zone, (float(center[0]), float(center[1])), False) >= 0


def parse_detections(metadata: dict):
    """Parse the output tensor into person detections scaled to the ISP output."""
    global last_detections
    bbox_normalization = intrinsics.bbox_normalization
    bbox_order = intrinsics.bbox_order
    threshold = args.threshold
    iou = args.iou
    max_detections = args.max_detections

    np_outputs = imx500.get_outputs(metadata, add_batch=True)
    input_w, input_h = imx500.get_input_size()
    if np_outputs is None:
        return last_detections
    if intrinsics.postprocess == "nanodet":
        boxes, scores, classes = postprocess_nanodet_detection(
            outputs=np_outputs[0], conf=threshold, iou_thres=iou, max_out_dets=max_detections
        )[0]
        from picamera2.devices.imx500.postprocess import scale_boxes

        boxes = scale_boxes(boxes, 1, 1, input_h, input_w, False, False)
    else:
        boxes, scores, classes = np_outputs[0][0], np_outputs[1][0], np_outputs[2][0]
        if bbox_normalization:
            boxes = boxes / input_h

        if bbox_order == "xy":
            boxes = boxes[:, [1, 0, 3, 2]]

    labels = get_labels()
    head_classes = config.get("head_classes", ["head"])
    selected_labels = {
        index for index, label in enumerate(labels)
        if label.strip().casefold() in {name.strip().casefold() for name in head_classes}
    }
    last_detections = [
        Detection(box, category, score, metadata)
        for box, score, category in zip(boxes, scores, classes)
        if float(score) > threshold and int(category) in selected_labels
    ]
    return last_detections


@lru_cache
def get_labels():
    labels = intrinsics.labels

    if intrinsics.ignore_dash_labels:
        labels = [label for label in labels if label and label != "-"]
    return labels


def draw_detections(request, stream="main"):
    """Draw the detections for this request onto the ISP output."""
    detections = last_results
    if detections is None:
        return
    labels = get_labels()
    with MappedArray(request, stream) as m:
        for detection in detections:
            x, y, w, h = detection.box
            label = (
                f"ID {detection.track_id} "
                f"{labels[int(detection.category)]} ({detection.conf:.2f})"
            )

            (text_width, text_height), baseline = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
            text_x = max(0, min(x + 5, m.array.shape[1] - text_width - 1))
            text_y = max(text_height + baseline, y - 5)
            overlay = m.array.copy()
            cv2.rectangle(
                overlay,
                (text_x, text_y - text_height),
                (text_x + text_width, text_y + baseline),
                (255, 255, 255),
                cv2.FILLED,
            )
            alpha = 0.30
            cv2.addWeighted(overlay, alpha, m.array, 1 - alpha, 0, m.array)
            label_thickness = max(1, counting_config.get("label_thickness", 1))
            cv2.putText(
                m.array,
                label,
                (text_x, text_y),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                (0, 0, 255),
                label_thickness,
            )
            cv2.rectangle(
                m.array,
                (x, y),
                (x + w, y + h),
                (0, 255, 0, 0),
                thickness=label_thickness,
            )

        if intrinsics.preserve_aspect_ratio:
            b_x, b_y, b_w, b_h = imx500.get_roi_scaled(request)
            color = (255, 0, 0)
            cv2.putText(m.array, "ROI", (b_x + 5, b_y + 15), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1)
            cv2.rectangle(m.array, (b_x, b_y), (b_x + b_w, b_y + b_h), (255, 0, 0, 0))

        cv2.polylines(m.array, [polygon.astype(np.int32)], True, (255, 0, 0), 2)
        line_points = np.asarray(counting_config["line"], dtype=np.int32)
        cv2.line(
            m.array,
            tuple(line_points[0]),
            tuple(line_points[1]),
            (0, 255, 255),
            max(1, counting_config.get("line_thickness", 2)),
        )
        count_lines = (
            f"Entries: {tracker.entries}",
            f"Exits: {tracker.exits}",
            f"Inside: {sum(track.inside_zone for track in tracker.tracks.values())}",
        )
        for index, text in enumerate(count_lines):
            position = (12, 28 + index * 28)
            cv2.putText(m.array, text, position, cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 0), 4)
            cv2.putText(m.array, text, position, cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)


def get_args():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--config",
        type=Path,
        default=Path(__file__).with_name("counting_config.json"),
        help="Path to the detection and counting configuration JSON",
    )
    parser.add_argument("--model", type=str, help="Path of the model")
    parser.add_argument("--fps", type=int, help="Frames per second")
    parser.add_argument("--bbox-normalization", action=argparse.BooleanOptionalAction, default=None)
    parser.add_argument("--bbox-order", choices=["yx", "xy"], default=None)
    parser.add_argument("--threshold", type=float, help="Detection threshold")
    parser.add_argument("--iou", type=float, help="Set IoU threshold")
    parser.add_argument("--max-detections", type=int, help="Set maximum detections")
    parser.add_argument("--postprocess", choices=["", "nanodet"], default=None)
    parser.add_argument(
        "--preserve-aspect-ratio",
        action=argparse.BooleanOptionalAction,
        default=None,
    )
    parser.add_argument("--labels", type=str, help="Path to the labels file")
    parser.add_argument("--headless", action="store_true", help="Run without a preview window")
    parser.add_argument("--debug", action="store_true", help="Print detection and count diagnostics")
    parser.add_argument("--print-intrinsics", action="store_true")
    return parser.parse_args()


def load_config(path):
    with open(path, "r", encoding="utf-8") as config_file:
        config = json.load(config_file)
    if not isinstance(config, dict):
        raise ValueError("config root must be a JSON object")
    if config.get("model_type") not in ("yolo", "default", "head"):
        raise ValueError("config.model_type must be 'yolo', 'default', or 'head'")
    if not isinstance(config.get("models"), dict):
        raise ValueError("config.models must be an object")
    if not isinstance(config["models"].get(config["model_type"]), str):
        raise ValueError(f"config is missing models.{config['model_type']}")
    zone = config.get("detection_zone")
    if not isinstance(zone, dict) or not isinstance(zone.get("points"), list) or len(zone["points"]) < 3:
        raise ValueError("detection_zone.points must contain at least three [x, y] points")
    database_path = config.get("database_path")
    if not isinstance(database_path, str) or not database_path:
        raise ValueError("database_path must be a non-empty path")

    counting = config.get("counting")
    if not isinstance(counting, dict):
        raise ValueError("counting must be an object")
    if counting.get("mode") not in ("entry_only", "entry_exit"):
        raise ValueError("counting.mode must be 'entry_only' or 'entry_exit'")
    if counting.get("tracker") not in ("centroid", "bytetrack"):
        raise ValueError("counting.tracker must be 'centroid' or 'bytetrack'")

    tracker_name = counting["tracker"]
    tracker_key = f"{tracker_name}_tracker"
    tracker_config = config.get(tracker_key)
    if not isinstance(tracker_config, dict):
        raise ValueError(f"{tracker_key} must be an object")

    if tracker_name == "centroid":
        max_disappeared = tracker_config.get("max_disappeared", 20)
        max_distance = tracker_config.get("max_distance", 100)
        if type(max_disappeared) is not int or max_disappeared < 0:
            raise ValueError("centroid_tracker.max_disappeared must be a non-negative integer")
        if type(max_distance) not in (int, float) or not math.isfinite(max_distance) or max_distance <= 0:
            raise ValueError("centroid_tracker.max_distance must be a positive number")
    else:
        threshold_keys = (
            "track_high_thresh",
            "track_low_thresh",
            "new_track_thresh",
            "match_thresh",
        )
        for key in threshold_keys:
            value = tracker_config.get(key)
            if (
                type(value) not in (int, float)
                or not math.isfinite(value)
                or not 0 <= value <= 1
            ):
                raise ValueError(f"bytetrack_tracker.{key} must be a number in [0, 1]")
        track_buffer = tracker_config.get("track_buffer")
        if type(track_buffer) is not int or track_buffer < 0:
            raise ValueError("bytetrack_tracker.track_buffer must be a non-negative integer")
        if type(tracker_config.get("fuse_score")) is not bool:
            raise ValueError("bytetrack_tracker.fuse_score must be a boolean")
    if counting.get("entry_direction") not in ("positive", "negative"):
        raise ValueError("counting.entry_direction must be 'positive' or 'negative'")
    line = counting.get("line")
    if not isinstance(line, list) or len(line) != 2:
        raise ValueError("counting.line must contain two [x, y] points")
    if any(
        not isinstance(point, list)
        or len(point) != 2
        or any(type(value) not in (int, float) or not math.isfinite(value) for value in point)
        for point in line
    ):
        raise ValueError("counting.line endpoints must contain finite [x, y] coordinates")
    if line[0] == line[1]:
        raise ValueError("counting.line endpoints must be different")
    if type(counting.get("snapshot_interval_seconds", 300)) not in (int, float):
        raise ValueError("counting.snapshot_interval_seconds must be a number")
    if counting.get("snapshot_interval_seconds", 300) <= 0:
        raise ValueError("counting.snapshot_interval_seconds must be positive")
    if type(counting.get("label_thickness", 1)) is not int or counting["label_thickness"] < 1:
        raise ValueError("counting.label_thickness must be a positive integer")

    attendance = config.get("attendance")
    if not isinstance(attendance, dict):
        raise ValueError("attendance must be an object")
    if attendance.get("timezone") != "system-local":
        raise ValueError("attendance.timezone must be 'system-local'")
    parsed_windows = []
    for phase in ("entry", "exit"):
        window = attendance.get(f"{phase}_window")
        if not isinstance(window, dict):
            raise ValueError(f"attendance.{phase}_window must be an object")
        start = parse_clock_time(window.get("start"), f"attendance.{phase}_window.start")
        end = parse_clock_time(window.get("end"), f"attendance.{phase}_window.end")
        if start >= end:
            raise ValueError(f"attendance.{phase}_window.start must be before end")
        parsed_windows.append((start, end, phase))
    if parsed_windows[0][0] < parsed_windows[1][1] and parsed_windows[1][0] < parsed_windows[0][1]:
        raise ValueError("attendance entry and exit windows must not overlap")

    for key in ("scan_interval_seconds", "scan_duration_seconds"):
        value = attendance.get(key)
        if type(value) not in (int, float) or not math.isfinite(value) or value <= 0:
            raise ValueError(f"attendance.{key} must be a positive number")

    staff = attendance.get("staff")
    if not isinstance(staff, dict):
        raise ValueError("attendance.staff must be a dictionary keyed by BLE MAC address or UUID")
    for identifier, record in staff.items():
        try:
            normalize_ble_identifier(identifier)
        except ValueError as exc:
            raise ValueError(
                f"attendance.staff key must be a BLE MAC address or UUID: {identifier!r}"
            ) from exc
        if (
            not isinstance(record, dict)
            or not isinstance(record.get("name"), str)
            or not record["name"].strip()
            or type(record.get("age")) is not int
            or record["age"] < 0
        ):
            raise ValueError(
                f"attendance.staff[{identifier!r}] must define a non-empty name and non-negative integer age"
            )
    return config


def main():
    global args, config, imx500, intrinsics, picam2, polygon, tracker, last_results, counting_config
    args = get_args()
    try:
        config = load_config(args.config)
    except (OSError, json.JSONDecodeError, ValueError) as exc:
        print(f"Unable to load counting config {args.config}: {exc}", file=sys.stderr)
        return 1

    counting_config = config["counting"]
    if args.model is None:
        model_path = config.get("head_model") or config["models"][config["model_type"]]
    else:
        model_path = args.model

    imx500 = IMX500(model_path)
    intrinsics = imx500.network_intrinsics
    if not intrinsics:
        intrinsics = NetworkIntrinsics()
        intrinsics.task = "object detection"
    elif intrinsics.task != "object detection":
        print("Network is not an object detection task", file=sys.stderr)
        return 1

    for key, value in vars(args).items():
        if key == "labels" and value is not None:
            with open(value, "r", encoding="utf-8") as label_file:
                intrinsics.labels = label_file.read().splitlines()
        elif hasattr(intrinsics, key) and value is not None:
            setattr(intrinsics, key, value)

    if intrinsics.labels is None:
        labels_path = Path(
            config.get("head_labels")
            or Path(__file__).resolve().parent
            / "picamera2-examples/examples/imx500/assets/coco_labels.txt"
        )
        if not labels_path.is_absolute():
            labels_path = args.config.resolve().parent / labels_path
        with labels_path.open("r", encoding="utf-8") as label_file:
            intrinsics.labels = label_file.read().splitlines()
    intrinsics.update_with_defaults()

    if intrinsics.bbox_normalization is None:
        intrinsics.bbox_normalization = True
    if intrinsics.bbox_order is None:
        intrinsics.bbox_order = "yx"

    if args.print_intrinsics:
        print(intrinsics)
        return 0

    labels = get_labels()
    selected_classes = {name.strip().casefold() for name in config.get("head_classes", ["head"])}
    if not any(label.strip().casefold() in selected_classes for label in labels):
        print(
            f"The model labels do not contain configured classes {sorted(selected_classes)}",
            file=sys.stderr,
        )
        return 1

    args.threshold = config.get("threshold", 0.2) if args.threshold is None else args.threshold
    args.iou = config.get("iou", 0.65) if args.iou is None else args.iou
    args.max_detections = (
        config.get("max_detections", 10)
        if args.max_detections is None
        else args.max_detections
    )
    if not math.isfinite(args.threshold) or not 0 <= args.threshold <= 1:
        print("--threshold must be in [0, 1]", file=sys.stderr)
        return 1

    tracker_key = f"{counting_config['tracker']}_tracker"
    tracker_config = config[tracker_key]
    database_path = Path(config["database_path"]).expanduser()
    if not database_path.is_absolute():
        database_path = args.config.resolve().parent / database_path
    database = CountingDatabase(database_path)
    supabase_credentials = load_supabase_credentials(
        config,
        args.config.resolve().parent / "device.env",
    )
    upload_stop = threading.Event()
    upload_thread = None
    if supabase_credentials is not None:
        upload_thread = threading.Thread(
            target=supabase_upload_thread,
            args=(database, supabase_credentials, upload_stop),
            daemon=True,
            name="supabase-count-upload",
        )
        upload_thread.start()
    else:
        print(
            "Supabase count upload disabled: configure SUPABASE_URL, "
            "SUPABASE_ANON_KEY, DEVICE_ID, and DEVICE_KEY.",
            file=sys.stderr,
            flush=True,
        )
    if counting_config["tracker"] == "bytetrack":
        tracker = ByteTrackLite(
            database,
            tracker_config["track_high_thresh"],
            tracker_config["track_low_thresh"],
            tracker_config["new_track_thresh"],
            tracker_config["track_buffer"],
            tracker_config["match_thresh"],
            tracker_config["fuse_score"],
        )
    else:
        tracker = CentroidTracker(
            tracker_config.get("max_disappeared", 20),
            tracker_config.get("max_distance", 100),
            database,
        )
    polygon = np.asarray(config["detection_zone"]["points"], dtype=np.float32)
    frame_rate = args.fps or config.get("frame_rate") or intrinsics.inference_rate or 30

    if args.debug:
        print(
            f"model={model_path} input_size={imx500.get_input_size()} "
            f"bbox_normalization={intrinsics.bbox_normalization} "
            f"bbox_order={intrinsics.bbox_order} threshold={args.threshold} "
            f"classes={config.get('head_classes', ['head'])} tracker={counting_config['tracker']} "
            f"count_mode={counting_config['mode']} fps={frame_rate}",
            flush=True,
        )

    picam2 = Picamera2(imx500.camera_num)
    camera_config = picam2.create_preview_configuration(
        main={"size": tuple(config.get("image_size", [640, 480])), "format": "XBGR8888"},
        controls={"FrameRate": frame_rate},
        buffer_count=12,
    )

    imx500.show_network_fw_progress_bar()
    picam2.start(camera_config, show_preview=not args.headless)
    configured_width, configured_height = tuple(config.get("image_size", [640, 480]))
    actual_size = picam2.camera_configuration()["main"]["size"]
    actual_width, actual_height = tuple(actual_size)
    if (actual_width, actual_height) != (configured_width, configured_height):
        print(
            f"Warning: preview/main stream resolved to {actual_width}x{actual_height}; "
            f"config requested {configured_width}x{configured_height}. "
            "Scaling zone and counting line to the actual stream.",
            file=sys.stderr,
            flush=True,
        )
        width_scale = actual_width / configured_width
        height_scale = actual_height / configured_height
        polygon[:] = polygon * np.asarray(
            [width_scale, height_scale],
            dtype=np.float32,
        )
        counting_config["line"] = [
            [point[0] * width_scale, point[1] * height_scale]
            for point in counting_config["line"]
        ]
    print(
        f"Preview/main stream: {actual_width}x{actual_height}",
        flush=True,
    )
    if intrinsics.preserve_aspect_ratio:
        imx500.set_auto_aspect_ratio()

    attendance_config = config["attendance"]
    scanner_stop = threading.Event()
    scanner_thread = None
    if attendance_config["staff"]:
        scanner_thread = threading.Thread(
            target=attendance_scanner_thread,
            args=(attendance_config, database, scanner_stop),
            daemon=True,
            name="staff-attendance-ble",
        )
        scanner_thread.start()
    else:
        print(
            "Staff attendance scanning disabled: add staff MAC/name/age records "
            "to attendance.staff in the config.",
            flush=True,
        )

    last_results = []
    picam2.pre_callback = None if args.headless else draw_detections
    snapshot_interval = float(counting_config.get("snapshot_interval_seconds", 300))
    last_snapshot = time.monotonic()
    snapshot_in_progress = False

    def flush_count_snapshot(reason, force=False):
        nonlocal snapshot_in_progress
        if snapshot_in_progress:
            return False
        entries = tracker.entries
        exits = 0 if counting_config["mode"] == "entry_only" else tracker.exits
        if not force and entries == 0 and exits == 0:
            return False
        snapshot_in_progress = True
        try:
            database.record_count_snapshot(
                entries,
                exits,
                counting_config["mode"],
                reason,
            )
            tracker.entries = 0
            tracker.exits = 0
            return True
        except sqlite3.Error as exc:
            print(f"Unable to store count snapshot: {exc}", file=sys.stderr, flush=True)
            return False
        finally:
            snapshot_in_progress = False

    def handle_shutdown_signal(signum, frame):
        flush_count_snapshot(f"signal_{signum}")
        raise KeyboardInterrupt

    previous_excepthook = sys.excepthook

    def crash_excepthook(exc_type, exc_value, exc_traceback):
        flush_count_snapshot("crash")
        previous_excepthook(exc_type, exc_value, exc_traceback)

    sys.excepthook = crash_excepthook
    atexit.register(flush_count_snapshot, "exit")
    for shutdown_signal in (signal.SIGINT, signal.SIGTERM):
        signal.signal(shutdown_signal, handle_shutdown_signal)

    try:
        while True:
            metadata = picam2.capture_metadata()
            detections = parse_detections(metadata)
            last_results = tracker.update(detections)
            now = time.monotonic()
            if now - last_snapshot >= snapshot_interval:
                flush_count_snapshot("five_minute_interval", force=True)
                last_snapshot = now
            if args.headless:
                print(
                    f"entries={tracker.entries} exits={tracker.exits} "
                    f"active={sum(track.missed == 0 for track in tracker.tracks.values())}",
                    flush=True,
                )
            elif args.debug:
                print(
                    f"person_detections={len(detections)} entries={tracker.entries} "
                    f"exits={tracker.exits} boxes={[detection.box for detection in detections]}",
                    flush=True,
                )
    except KeyboardInterrupt:
        pass
    finally:
        flush_count_snapshot("shutdown")
        upload_stop.set()
        if upload_thread is not None:
            upload_thread.join(timeout=12)
        picam2.stop()
        scanner_stop.set()
        if scanner_thread is not None:
            scanner_thread.join(timeout=attendance_config["scan_duration_seconds"] + 2)
    return 0


if __name__ == "__main__":
    sys.exit(main())
