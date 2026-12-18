#!/usr/bin/env python3
"""IMX500 person detection with demo-style overlays and zone entry/exit counts."""

import asyncio
import argparse
from contextlib import closing
import json
import math
import re
import sqlite3
import sys
import threading
import time
from dataclasses import dataclass
from datetime import datetime, timedelta
from functools import lru_cache
from pathlib import Path
from uuid import UUID

import cv2
import numpy as np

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


class CentroidTracker:
    def __init__(
        self,
        max_disappeared,
        max_distance,
        count_initial_inside_as_entry,
        database,
    ):
        self.max_disappeared = max_disappeared
        self.max_distance = max_distance
        self.count_initial_inside_as_entry = count_initial_inside_as_entry
        self.database = database
        self.tracks = {}
        self.next_id = 1
        self.entries = 0
        self.exits = 0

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
            inside = center_in_zone(center, polygon)
            if inside != track.inside_zone:
                if inside:
                    self.entries += 1
                    self.database.record_count_event(track_id, "entry")
                else:
                    self.exits += 1
                    self.database.record_count_event(track_id, "exit")
            track.center = center
            track.inside_zone = inside
            track.missed = 0
            detection.track_id = track_id
            detection.inside_zone = inside
            matched_tracks.add(track_id)
            matched_detections.add(index)

        for index, detection in enumerate(detections):
            if index in matched_detections:
                continue
            x, y, width, height = detection.box
            center = (x + width / 2, y + height / 2)
            inside = center_in_zone(center, polygon)
            track_id = self.next_id
            self.tracks[track_id] = Track(track_id, center, inside)
            detection.track_id = track_id
            detection.inside_zone = inside
            if inside and self.count_initial_inside_as_entry:
                self.entries += 1
                self.database.record_count_event(track_id, "entry")
            self.next_id += 1

        expired = [
            track_id
            for track_id, track in self.tracks.items()
            if track.missed > self.max_disappeared
        ]
        for track_id in expired:
            del self.tracks[track_id]

        return detections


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
                    event_timestamp TEXT NOT NULL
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

    def record_attendance(self, ble_identifier, staff, phase, occurred_at):
        attendance_date = occurred_at.date().isoformat()
        entry_time = occurred_at.isoformat(timespec="seconds") if phase == "entry" else None
        exit_time = occurred_at.isoformat(timespec="seconds") if phase == "exit" else None
        with closing(self._connect()) as connection, connection:
            connection.execute(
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
                    database.record_attendance(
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

        await asyncio.sleep(max(0.0, scan_interval - timeout))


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
    person_class_ids = {
        index for index, label in enumerate(labels) if label.strip().casefold() == "person"
    }
    last_detections = [
        Detection(box, category, score, metadata)
        for box, score, category in zip(boxes, scores, classes)
        if float(score) > threshold and int(category) in person_class_ids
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
            cv2.putText(m.array, label, (text_x, text_y), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 1)
            cv2.rectangle(m.array, (x, y), (x + w, y + h), (0, 255, 0, 0), thickness=2)

        if intrinsics.preserve_aspect_ratio:
            b_x, b_y, b_w, b_h = imx500.get_roi_scaled(request)
            color = (255, 0, 0)
            cv2.putText(m.array, "ROI", (b_x + 5, b_y + 15), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1)
            cv2.rectangle(m.array, (b_x, b_y), (b_x + b_w, b_y + b_h), (255, 0, 0, 0))

        cv2.polylines(m.array, [polygon.astype(np.int32)], True, (255, 0, 0), 2)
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
    if config.get("model_type") not in ("yolo", "default"):
        raise ValueError("config.model_type must be 'yolo' or 'default'")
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
    if attendance["scan_duration_seconds"] > attendance["scan_interval_seconds"]:
        raise ValueError("attendance.scan_duration_seconds must not exceed scan_interval_seconds")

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
    global args, config, imx500, intrinsics, picam2, polygon, tracker, last_results
    args = get_args()
    try:
        config = load_config(args.config)
    except (OSError, json.JSONDecodeError, ValueError) as exc:
        print(f"Unable to load counting config {args.config}: {exc}", file=sys.stderr)
        return 1

    model_path = args.model or config["models"][config["model_type"]]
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
        labels_path = (
            Path(__file__).resolve().parent
            / "picamera2-examples/examples/imx500/assets/coco_labels.txt"
        )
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
    if not any(label.strip().casefold() == "person" for label in labels):
        print("The model labels do not contain a person class", file=sys.stderr)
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

    tracker_config = config.get("tracker", {})
    database_path = Path(config["database_path"]).expanduser()
    if not database_path.is_absolute():
        database_path = args.config.resolve().parent / database_path
    database = CountingDatabase(database_path)
    tracker = CentroidTracker(
        tracker_config.get("max_disappeared", 20),
        tracker_config.get("max_distance", 100),
        tracker_config.get("count_initial_inside_as_entry", True),
        database,
    )
    polygon = np.asarray(config["detection_zone"]["points"], dtype=np.float32)
    frame_rate = args.fps or config.get("frame_rate") or intrinsics.inference_rate or 30

    if args.debug:
        print(
            f"model={model_path} input_size={imx500.get_input_size()} "
            f"bbox_normalization={intrinsics.bbox_normalization} "
            f"bbox_order={intrinsics.bbox_order} threshold={args.threshold} "
            f"person_class_only=True",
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
    try:
        while True:
            metadata = picam2.capture_metadata()
            detections = parse_detections(metadata)
            last_results = tracker.update(detections)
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
        picam2.stop()
        scanner_stop.set()
        if scanner_thread is not None:
            scanner_thread.join(timeout=attendance_config["scan_duration_seconds"] + 2)
    return 0


if __name__ == "__main__":
    sys.exit(main())
