#!/usr/bin/env python3
"""IMX500 object detection with centroid tracking and zone entry/exit counts."""

import argparse
import json
import math
import sys
import time
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from picamera2 import MappedArray, Picamera2
from picamera2.devices import IMX500
from picamera2.devices.imx500 import NetworkIntrinsics, postprocess_nanodet_detection


FONT = cv2.FONT_HERSHEY_SIMPLEX
COCO80 = [
    "person", "bicycle", "car", "motorcycle", "airplane", "bus", "train", "truck", "boat",
    "traffic light", "fire hydrant", "stop sign", "parking meter", "bench", "bird", "cat",
    "dog", "horse", "sheep", "cow", "elephant", "bear", "zebra", "giraffe", "backpack",
    "umbrella", "handbag", "tie", "suitcase", "frisbee", "skis", "snowboard", "sports ball",
    "kite", "baseball bat", "baseball glove", "skateboard", "surfboard", "tennis racket",
    "bottle", "wine glass", "cup", "fork", "knife", "spoon", "bowl", "banana", "apple",
    "sandwich", "orange", "broccoli", "carrot", "hot dog", "pizza", "donut", "cake", "chair",
    "couch", "potted plant", "bed", "dining table", "toilet", "tv", "laptop", "mouse",
    "remote", "keyboard", "cell phone", "microwave", "oven", "toaster", "sink",
    "refrigerator", "book", "clock", "vase", "scissors", "teddy bear", "hair drier",
    "toothbrush",
]


@dataclass
class Track:
    track_id: int
    centroid: tuple
    bbox: tuple
    confidence: float
    class_id: int
    label: str
    disappeared: int = 0
    inside_zone: bool = False


def load_config(path):
    with open(path, "r", encoding="utf-8") as config_file:
        config = json.load(config_file)
    if not isinstance(config, dict):
        raise ValueError("config root must be a JSON object")

    model_type = config.get("model_type")
    models = config.get("models")
    if model_type not in ("yolo", "default") or not isinstance(models, dict):
        raise ValueError("config must define model_type as 'yolo' or 'default' and a models object")
    if not isinstance(models.get(model_type), str) or not models[model_type]:
        raise ValueError(f"config is missing models.{model_type}")

    classes = config.get("classes", ["person"])
    if not isinstance(classes, list) or not classes or any(
        not isinstance(label, str) or not label for label in classes
    ):
        raise ValueError("classes must be a non-empty list of label names")

    image_size = config.get("image_size")
    if (
        not isinstance(image_size, list)
        or len(image_size) != 2
        or any(type(value) is not int or value <= 0 for value in image_size)
    ):
        raise ValueError("image_size must be [width, height] with positive integers")

    threshold = config.get("threshold", 0.2)
    if type(threshold) not in (int, float) or not math.isfinite(threshold) or not 0 <= threshold <= 1:
        raise ValueError("threshold must be a number in [0, 1]")
    config["threshold"] = float(threshold)

    zone = config.get("detection_zone")
    if not isinstance(zone, dict) or not isinstance(zone.get("points"), list) or len(zone["points"]) < 3:
        raise ValueError("detection_zone.points must contain at least three [x, y] points")
    if any(
        not isinstance(point, list)
        or len(point) != 2
        or any(type(value) not in (int, float) or not math.isfinite(value) for value in point)
        for point in zone["points"]
    ):
        raise ValueError("each detection zone point must contain two finite coordinates")

    tracker = config.get("tracker", {})
    if not isinstance(tracker, dict):
        raise ValueError("tracker must be an object")
    max_disappeared = tracker.get("max_disappeared", 20)
    max_distance = tracker.get("max_distance", 100)
    count_initial = tracker.get("count_initial_inside_as_entry", True)
    if type(max_disappeared) is not int or max_disappeared < 0:
        raise ValueError("tracker.max_disappeared must be a non-negative integer")
    if type(max_distance) not in (int, float) or not math.isfinite(max_distance) or max_distance <= 0:
        raise ValueError("tracker.max_distance must be a positive number")
    if type(count_initial) is not bool:
        raise ValueError("tracker.count_initial_inside_as_entry must be a boolean")

    frame_rate = config.get("frame_rate", 30)
    if type(frame_rate) is not int or frame_rate <= 0:
        raise ValueError("frame_rate must be a positive integer")
    iou = config.get("iou", 0.65)
    if type(iou) not in (int, float) or not math.isfinite(iou) or not 0 <= iou <= 1:
        raise ValueError("iou must be a number in [0, 1]")
    max_detections = config.get("max_detections", 10)
    if type(max_detections) is not int or max_detections <= 0:
        raise ValueError("max_detections must be a positive integer")
    config["tracker"] = {
        "max_disappeared": max_disappeared,
        "max_distance": float(max_distance),
        "count_initial_inside_as_entry": count_initial,
    }
    config["iou"] = float(iou)
    config["max_detections"] = max_detections
    return config


def center_in_zone(center, polygon):
    return cv2.pointPolygonTest(polygon, (float(center[0]), float(center[1])), False) >= 0


class CentroidTracker:
    """Greedy nearest-centroid matching with per-track zone transition counts."""

    def __init__(self, max_disappeared, max_distance, count_initial_inside_as_entry):
        self.max_disappeared = max_disappeared
        self.max_distance = max_distance
        self.count_initial_inside_as_entry = count_initial_inside_as_entry
        self.tracks = {}
        self.next_id = 1
        self.entries = 0
        self.exits = 0

    def _update_track(self, track, detection, inside):
        track.centroid = detection["centroid"]
        track.bbox = detection["bbox"]
        track.confidence = detection["confidence"]
        track.class_id = detection["class_id"]
        track.label = detection["label"]
        track.disappeared = 0

        if inside != track.inside_zone:
            if inside:
                self.entries += 1
            else:
                self.exits += 1
            track.inside_zone = inside

    def update(self, detections, polygon):
        for track in self.tracks.values():
            track.disappeared += 1

        pairs = []
        for track_id, track in self.tracks.items():
            for detection_index, detection in enumerate(detections):
                if track.class_id != detection["class_id"]:
                    continue
                distance = math.dist(track.centroid, detection["centroid"])
                if distance <= self.max_distance:
                    pairs.append((distance, track_id, detection_index))

        matched_tracks = set()
        matched_detections = set()
        for _, track_id, detection_index in sorted(pairs):
            if track_id in matched_tracks or detection_index in matched_detections:
                continue
            track = self.tracks[track_id]
            detection = detections[detection_index]
            inside = center_in_zone(detection["centroid"], polygon)
            self._update_track(track, detection, inside)
            matched_tracks.add(track_id)
            matched_detections.add(detection_index)

        for detection_index, detection in enumerate(detections):
            if detection_index in matched_detections:
                continue
            inside = center_in_zone(detection["centroid"], polygon)
            track = Track(
                track_id=self.next_id,
                centroid=detection["centroid"],
                bbox=detection["bbox"],
                confidence=detection["confidence"],
                class_id=detection["class_id"],
                label=detection["label"],
                inside_zone=inside,
            )
            self.tracks[self.next_id] = track
            if inside and self.count_initial_inside_as_entry:
                self.entries += 1
            self.next_id += 1

        expired = [
            track_id
            for track_id, track in self.tracks.items()
            if track.disappeared > self.max_disappeared
        ]
        for track_id in expired:
            del self.tracks[track_id]

        return [track for track in self.tracks.values() if track.disappeared == 0]


def get_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--config",
        type=Path,
        default=Path(__file__).with_name("counting_config.json"),
        help="Path to the detection and counting configuration JSON",
    )
    parser.add_argument("--model", help="Override the model path in the config")
    parser.add_argument("--fps", type=int, help="Override the configured camera frame rate")
    parser.add_argument("--threshold", type=float, help="Override the configured detection threshold")
    parser.add_argument("--iou", type=float, help="Override the configured detection NMS IoU threshold")
    parser.add_argument("--max-detections", type=int, help="Override the configured maximum detections")
    parser.add_argument("--classes", nargs="+", help="Override the configured label names")
    parser.add_argument("--bbox-normalization", action=argparse.BooleanOptionalAction, default=None)
    parser.add_argument("--bbox-order", choices=("yx", "xy"), default=None)
    parser.add_argument("--postprocess", choices=("", "nanodet"), default=None)
    parser.add_argument("--preserve-aspect-ratio", action=argparse.BooleanOptionalAction, default=None)
    parser.add_argument("--labels", help="Path to a model labels file")
    parser.add_argument("--headless", action="store_true", help="Run without a preview window")
    parser.add_argument("--debug", action="store_true", help="Print detection and tracking diagnostics")
    return parser.parse_args()


def main():
    global args, config, imx500, intrinsics, picam2, tracker, keep_ids, labels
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

    for key, value in (
        ("bbox_normalization", args.bbox_normalization),
        ("bbox_order", args.bbox_order),
        ("postprocess", args.postprocess),
        ("preserve_aspect_ratio", args.preserve_aspect_ratio),
    ):
        if value is not None:
            setattr(intrinsics, key, value)
    if args.labels:
        with open(args.labels, "r", encoding="utf-8") as label_file:
            intrinsics.labels = label_file.read().splitlines()
    if intrinsics.labels is None:
        intrinsics.labels = COCO80
    intrinsics.update_with_defaults()
    labels = intrinsics.labels
    if args.debug:
        print(
            f"IMX500 input_size={imx500.get_input_size()} "
            f"bbox_normalization={intrinsics.bbox_normalization} "
            f"bbox_order={intrinsics.bbox_order} "
            f"preserve_aspect_ratio={intrinsics.preserve_aspect_ratio}",
            flush=True,
        )

    classes = args.classes or config["classes"]
    keep_ids = {index for index, label in enumerate(labels) if label in classes}
    if not keep_ids:
        print(f"None of {classes} found in the model labels", file=sys.stderr)
        return 1

    threshold = config["threshold"] if args.threshold is None else args.threshold
    if not math.isfinite(threshold) or not 0 <= threshold <= 1:
        print("--threshold must be in [0, 1]", file=sys.stderr)
        return 1
    frame_rate = config["frame_rate"] if args.fps is None else args.fps
    if frame_rate <= 0:
        print("--fps must be a positive integer", file=sys.stderr)
        return 1
    iou = config["iou"] if args.iou is None else args.iou
    if not math.isfinite(iou) or not 0 <= iou <= 1:
        print("--iou must be in [0, 1]", file=sys.stderr)
        return 1
    max_detections = (
        config["max_detections"] if args.max_detections is None else args.max_detections
    )
    if max_detections <= 0:
        print("--max-detections must be a positive integer", file=sys.stderr)
        return 1

    tracker_config = config["tracker"]
    tracker = CentroidTracker(
        tracker_config["max_disappeared"],
        tracker_config["max_distance"],
        tracker_config["count_initial_inside_as_entry"],
    )
    polygon = np.asarray(config["detection_zone"]["points"], dtype=np.float32)
    frame_stats = {"fps": 0.0, "last_time": None}

    def parse_detections(metadata):
        outputs = imx500.get_outputs(metadata, add_batch=True)
        if outputs is None:
            return None

        input_width, input_height = imx500.get_input_size()
        if intrinsics.postprocess == "nanodet":
            boxes, scores, class_ids = postprocess_nanodet_detection(
                outputs=outputs[0],
                conf=threshold,
                iou_thres=iou,
                max_out_dets=max_detections,
            )[0]
            from picamera2.devices.imx500.postprocess import scale_boxes

            boxes = scale_boxes(boxes, 1, 1, input_height, input_width, False, False)
        else:
            boxes, scores, class_ids = outputs[0][0], outputs[1][0], outputs[2][0]
            if intrinsics.bbox_normalization:
                boxes = boxes / input_height
            if intrinsics.bbox_order == "xy":
                boxes = boxes[:, [1, 0, 3, 2]]

        detections = []
        for box, score, class_id in zip(boxes, scores, class_ids):
            class_id = int(class_id)
            if float(score) < threshold or class_id not in keep_ids:
                continue
            x, y, width, height = imx500.convert_inference_coords(box, metadata, picam2)
            bbox = (int(x), int(y), int(x + width), int(y + height))
            detections.append({
                "bbox": bbox,
                "centroid": ((bbox[0] + bbox[2]) / 2, (bbox[1] + bbox[3]) / 2),
                "confidence": float(score),
                "class_id": class_id,
                "label": labels[class_id],
            })
        return detections

    def on_frame(request):
        try:
            detections = parse_detections(request.get_metadata())
            if detections is None:
                return

            visible_tracks = tracker.update(detections, polygon)
            now = time.monotonic()
            if frame_stats["last_time"] is not None and now > frame_stats["last_time"]:
                instant_fps = 1.0 / (now - frame_stats["last_time"])
                frame_stats["fps"] = (
                    instant_fps if frame_stats["fps"] == 0
                    else 0.9 * frame_stats["fps"] + 0.1 * instant_fps
                )
            frame_stats["last_time"] = now

            if args.debug:
                print(
                    f"detections={len(detections)} active={len(visible_tracks)} "
                    f"entries={tracker.entries} exits={tracker.exits} "
                    f"boxes={[{'id': track.track_id, 'bbox': track.bbox, 'center': track.centroid} for track in visible_tracks]}",
                    flush=True,
                )
            if not args.headless:
                draw_frame(request, visible_tracks, tracker, polygon, frame_stats["fps"])
        except Exception as exc:
            print(f"Frame processing failed: {exc}", file=sys.stderr, flush=True)

    picam2 = Picamera2(imx500.camera_num)
    camera_config = picam2.create_preview_configuration(
        main={"size": tuple(config["image_size"]), "format": "XBGR8888"},
        controls={"FrameRate": frame_rate},
        buffer_count=12,
    )

    imx500.show_network_fw_progress_bar()
    picam2.pre_callback = on_frame
    picam2.start(camera_config, show_preview=not args.headless)
    if intrinsics.preserve_aspect_ratio:
        imx500.set_auto_aspect_ratio()

    try:
        while True:
            time.sleep(1)
            if args.headless:
                print(
                    f"{frame_stats['fps']:.1f} fps | entries: {tracker.entries} "
                    f"| exits: {tracker.exits} | active: "
                    f"{sum(track.disappeared == 0 for track in tracker.tracks.values())}",
                    flush=True,
                )
    except KeyboardInterrupt:
        pass
    finally:
        picam2.stop()
    return 0


def draw_frame(request, tracks, tracker, polygon, fps):
    with MappedArray(request, "main") as mapped:
        frame_height, frame_width = mapped.array.shape[:2]
        cv2.polylines(mapped.array, [polygon.astype(np.int32)], True, (255, 0, 0, 255), 2)

        for track in tracks:
            x1, y1, x2, y2 = track.bbox
            x1 = max(0, min(frame_width - 1, x1))
            y1 = max(0, min(frame_height - 1, y1))
            x2 = max(0, min(frame_width - 1, x2))
            y2 = max(0, min(frame_height - 1, y2))
            if x2 <= x1 or y2 <= y1:
                continue
            color = (0, 220, 0, 255) if track.inside_zone else (0, 165, 255, 255)
            cv2.rectangle(mapped.array, (x1, y1), (x2, y2), color, 3)
            center = (
                max(0, min(frame_width - 1, int(track.centroid[0]))),
                max(0, min(frame_height - 1, int(track.centroid[1]))),
            )
            cv2.circle(mapped.array, center, 5, color, -1)
            cv2.putText(
                mapped.array,
                f"#{track.track_id} {track.label} {track.confidence:.2f}",
                (x1, max(18, y1 - 6)),
                FONT,
                0.5,
                color,
                1,
                cv2.LINE_AA,
            )

        lines = [
            f"Entries: {tracker.entries}",
            f"Exits: {tracker.exits}",
            f"Inside: {sum(track.inside_zone and track.disappeared == 0 for track in tracker.tracks.values())}",
            f"{fps:.1f} FPS",
        ]
        for index, text in enumerate(lines):
            y = 26 + index * 26
            cv2.putText(mapped.array, text, (12, y), FONT, 0.7, (0, 0, 0, 255), 4, cv2.LINE_AA)
            cv2.putText(mapped.array, text, (12, y), FONT, 0.7, (0, 255, 255, 255), 2, cv2.LINE_AA)


if __name__ == "__main__":
    sys.exit(main())
