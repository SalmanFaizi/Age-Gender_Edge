#!/usr/bin/env python3
"""Use the Pi camera to draw and save a detection polygon and counting line."""

import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np
from picamera2 import Picamera2


WINDOW_NAME = "Detection zone and counting line setup"
MAX_PREVIEW_SIZE = (1024, 720)


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--config",
        "-i",
        "--input",
        dest="config",
        type=Path,
        default=Path(__file__).with_name("counting_config.json"),
        help="Input config JSON whose image_size is used for camera setup",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path(__file__).with_name("detection_zone_and_line.json"),
        help="Standalone detection-zone-and-line JSON path",
    )
    parser.add_argument(
        "--output-only",
        action="store_true",
        help="Save coordinates only to --output without modifying --config",
    )
    parser.add_argument(
        "--no-update-config",
        action="store_true",
        dest="output_only",
        help="Alias for --output-only",
    )
    return parser.parse_args()


def preview_size(frame, max_size=MAX_PREVIEW_SIZE):
    height, width = frame.shape[:2]
    scale = min(max_size[0] / width, max_size[1] / height, 1.0)
    return max(1, round(width * scale)), max(1, round(height * scale))


def scale_points(points, source_size, target_size):
    source_width, source_height = source_size
    target_width, target_height = target_size
    scale_x = target_width / source_width
    scale_y = target_height / source_height
    return [
        [
            min(target_width - 1, max(0, round(x * scale_x))),
            min(target_height - 1, max(0, round(y * scale_y))),
        ]
        for x, y in points
    ]


def main():
    args = parse_args()
    try:
        with args.config.open("r", encoding="utf-8") as config_file:
            config = json.load(config_file)
        if not isinstance(config, dict):
            raise ValueError("config root must be a JSON object")
        configured_size = config.get("image_size")
        if (
            not isinstance(configured_size, list)
            or len(configured_size) != 2
            or any(type(value) is not int or value <= 0 for value in configured_size)
        ):
            raise ValueError("image_size must be [width, height] with positive integers")
        if not args.output_only:
            if not isinstance(config.get("detection_zone"), dict):
                raise ValueError("config.detection_zone must be an object")
            if not isinstance(config.get("counting"), dict):
                raise ValueError("config.counting must be an object")
        if args.config.resolve() == args.output.resolve():
            raise ValueError("--output must not overwrite the counting config")
    except (OSError, json.JSONDecodeError, ValueError) as exc:
        print(f"Unable to read camera config {args.config}: {exc}", file=sys.stderr)
        return 1

    camera = None
    try:
        camera = Picamera2()
        camera_config = camera.create_preview_configuration(
            main={"size": tuple(configured_size), "format": "RGB888"}
        )
        camera.start(camera_config)
        actual_width, actual_height = camera.camera_configuration()["main"]["size"]
        print(f"Camera stream: {actual_width}x{actual_height}", flush=True)

        polygon = []
        line = []
        mode = None
        frozen_frame = None
        skip_remaining = 0
        preview_width = actual_width
        preview_height = actual_height

        def display_to_frame(x, y):
            return (
                min(actual_width - 1, max(0, round(x * actual_width / preview_width))),
                min(actual_height - 1, max(0, round(y * actual_height / preview_height))),
            )

        def on_mouse(event, x, y, flags, userdata):
            nonlocal polygon, line, mode
            if event == cv2.EVENT_RBUTTONDOWN:
                if mode == "polygon" and polygon:
                    polygon.pop()
                elif mode == "line" and line:
                    line.pop()
                return
            if event != cv2.EVENT_LBUTTONDOWN:
                return

            point = display_to_frame(x, y)
            if mode == "polygon":
                polygon.append(point)
            elif mode == "line" and len(line) < 2:
                line.append(point)

        cv2.namedWindow(WINDOW_NAME, cv2.WINDOW_AUTOSIZE)
        cv2.setMouseCallback(WINDOW_NAME, on_mouse)
        print(
            "Live view: n skips 10 frames; c selects/freezes a frame; q exits. "
            "On frozen view: p draws polygon, L draws line, s saves, q exits. "
            "Left-click adds points; right-click undoes; Enter finishes polygon.",
            flush=True,
        )

        while True:
            if frozen_frame is None:
                frame_rgb = camera.capture_array("main")
                if skip_remaining:
                    skip_remaining -= 1
                    if skip_remaining == 0:
                        print("Skipped 10 frames. Press c to select the current frame.", flush=True)
                    continue
                frame = cv2.cvtColor(frame_rgb, cv2.COLOR_RGB2BGR)
            else:
                frame = frozen_frame.copy()

            preview_width, preview_height = preview_size(frame)
            display = cv2.resize(frame, (preview_width, preview_height))
            scale_x = preview_width / actual_width
            scale_y = preview_height / actual_height

            if polygon:
                points = np.asarray(
                    [(round(x * scale_x), round(y * scale_y)) for x, y in polygon],
                    dtype=np.int32,
                )
                for point in points:
                    cv2.circle(display, tuple(point), 5, (0, 255, 0), -1)
                if len(points) > 1:
                    cv2.polylines(display, [points], mode != "polygon", (0, 255, 0), 2)

            if line:
                line_points = np.asarray(
                    [(round(x * scale_x), round(y * scale_y)) for x, y in line],
                    dtype=np.int32,
                )
                for point in line_points:
                    cv2.circle(display, tuple(point), 5, (0, 255, 255), -1)
                if len(line_points) == 2:
                    cv2.line(display, tuple(line_points[0]), tuple(line_points[1]), (0, 255, 255), 2)

            if frozen_frame is None:
                instruction = (
                    "LIVE: n skip 10 frames | c select frame | q quit"
                    if not skip_remaining
                    else f"Skipping frames: {skip_remaining}"
                )
            else:
                instruction = "p polygon | L line | s save | q quit | right-click undo"
            cv2.putText(
                display,
                instruction,
                (12, 28),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (255, 255, 255),
                2,
                cv2.LINE_AA,
            )
            cv2.imshow(WINDOW_NAME, display)

            key = cv2.waitKey(1) & 0xFF
            if key == ord("q"):
                return 0

            if frozen_frame is None:
                if key == ord("n"):
                    skip_remaining = 10
                    print("Skipping the next 10 camera frames.", flush=True)
                elif key == ord("c"):
                    frozen_frame = frame.copy()
                    print(
                        f"Selected frame: {actual_width}x{actual_height}. "
                        "Press p to draw the detection polygon or L to draw the counting line.",
                        flush=True,
                    )
                continue

            if key == ord("p"):
                polygon = []
                mode = "polygon"
                print("Click polygon vertices; press Enter when finished. Right-click undoes.", flush=True)
            elif key in (ord("l"), ord("L")):
                line = []
                mode = "line"
                print("Click the two counting-line endpoints. Right-click undoes.", flush=True)
            elif key in (10, 13) and mode == "polygon":
                if len(polygon) >= 3:
                    mode = None
                    print(f"Polygon finished with {len(polygon)} points.", flush=True)
                else:
                    print("A polygon needs at least 3 points.", flush=True)
            elif key == ord("s"):
                if len(polygon) < 3 or len(line) != 2:
                    print("Draw a polygon with at least 3 points and a line with 2 endpoints before saving.", flush=True)
                    continue
                saved_polygon = scale_points(
                    polygon,
                    (actual_width, actual_height),
                    configured_size,
                )
                saved_line = scale_points(
                    line,
                    (actual_width, actual_height),
                    configured_size,
                )
                output = {
                    "image_size": configured_size,
                    "detection_zone": {"points": saved_polygon},
                    "line": saved_line,
                }
                if not args.output_only:
                    config["detection_zone"]["points"] = saved_polygon
                    config["counting"]["line"] = saved_line
                    with args.config.open("w", encoding="utf-8") as config_file:
                        json.dump(config, config_file, indent=2)
                        config_file.write("\n")
                args.output.parent.mkdir(parents=True, exist_ok=True)
                with args.output.open("w", encoding="utf-8") as output_file:
                    json.dump(output, output_file, indent=2)
                    output_file.write("\n")
                print(
                    f"Saved coordinates scaled from {actual_width}x{actual_height} "
                    f"to {configured_size[0]}x{configured_size[1]}.",
                    flush=True,
                )
                if not args.output_only:
                    print(f"Updated counting config: {args.config}", flush=True)
                else:
                    print(f"Input config was not modified: {args.config}", flush=True)
                print(f"Saved zone and line to {args.output}", flush=True)
                return 0
    except (OSError, RuntimeError, cv2.error) as exc:
        print(f"Camera/preview setup failed: {exc}", file=sys.stderr)
        return 1
    finally:
        if camera is not None:
            camera.stop()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    sys.exit(main())
