#!/usr/bin/env python3
"""Benchmark a configured YOLO face detector on a camera or video source."""

import argparse
import json
import sys
import time
from collections import deque
from pathlib import Path

import cv2
import numpy as np


BASE_DIR = Path(__file__).resolve().parent
DEFAULT_CONFIG = BASE_DIR / "config.json"


def _resolve_path(value: str, config_path: Path) -> Path:
    path = Path(value).expanduser()
    return path if path.is_absolute() else config_path.resolve().parent / path


def _load_detector_config(config_path: Path) -> dict:
    try:
        with config_path.open("r", encoding="utf-8") as config_file:
            config = json.load(config_file)
    except (OSError, json.JSONDecodeError) as exc:
        raise RuntimeError(f"Unable to load detector config {config_path}: {exc}") from exc

    detector_config = config.get("pi_inference", {}).get("face_detector")
    if not isinstance(detector_config, dict):
        detector_config = config.get("face_detector")
    if not isinstance(detector_config, dict):
        raise ValueError(
            f"{config_path} must contain pi_inference.face_detector or face_detector"
        )

    model_path = detector_config.get("model_path")
    if not isinstance(model_path, str) or not model_path.strip():
        raise ValueError("face_detector.model_path must be a non-empty path")
    confidence = detector_config.get("confidence", 0.25)
    if type(confidence) not in (int, float) or not 0 < confidence <= 1:
        raise ValueError("face_detector.confidence must be in (0, 1]")
    image_size = detector_config.get("image_size", 640)
    if type(image_size) is not int or image_size < 1:
        raise ValueError("face_detector.image_size must be a positive integer")
    backend = detector_config.get("backend", "ultralytics")
    if backend not in ("ultralytics", "onnxruntime"):
        raise ValueError("face_detector.backend must be 'ultralytics' or 'onnxruntime'")
    num_threads = detector_config.get("num_threads", 2)
    if type(num_threads) is not int or num_threads < 1:
        raise ValueError("face_detector.num_threads must be a positive integer")

    return {
        "backend": backend,
        "confidence": float(confidence),
        "image_size": image_size,
        "model_path": _resolve_path(model_path, config_path),
        "onnx_model_path": _resolve_path(
            detector_config.get(
                "onnx_model_path",
                str(Path(model_path).with_suffix(".onnx")),
            ),
            config_path,
        ),
        "num_threads": num_threads,
    }


def _open_detector(config: dict):
    if config["backend"] == "ultralytics":
        try:
            from ultralytics import YOLO
        except ImportError as exc:
            raise RuntimeError(
                "The ultralytics backend requires the ultralytics package"
            ) from exc
        if not config["model_path"].is_file():
            raise FileNotFoundError(f"YOLO face model not found: {config['model_path']}")
        model = YOLO(str(config["model_path"]))
        return model, None, None

    if not config["onnx_model_path"].is_file():
        raise FileNotFoundError(
            f"ONNX face model not found: {config['onnx_model_path']}"
        )
    try:
        import onnxruntime as ort
    except ImportError as exc:
        raise RuntimeError(
            "The onnxruntime backend requires the onnxruntime package"
        ) from exc

    options = ort.SessionOptions()
    options.intra_op_num_threads = config["num_threads"]
    session = ort.InferenceSession(
        str(config["onnx_model_path"]),
        sess_options=options,
        providers=["CPUExecutionProvider"],
    )
    inputs = session.get_inputs()
    if len(inputs) != 1:
        raise ValueError("Expected a single-input YOLO ONNX model")
    input_shape = inputs[0].shape
    if len(input_shape) != 4 or input_shape[1] != 3:
        raise ValueError(
            f"Expected a YOLO ONNX input shaped [1, 3, height, width], got {input_shape}"
        )
    input_height = (
        input_shape[2]
        if isinstance(input_shape[2], int) and input_shape[2] > 0
        else config["image_size"]
    )
    input_width = (
        input_shape[3]
        if isinstance(input_shape[3], int) and input_shape[3] > 0
        else config["image_size"]
    )
    return session, inputs[0].name, (input_width, input_height)


def _letterbox(frame: np.ndarray, size: tuple[int, int]):
    target_width, target_height = size
    height, width = frame.shape[:2]
    scale = min(target_width / width, target_height / height)
    resized_width = int(round(width * scale))
    resized_height = int(round(height * scale))
    resized = cv2.resize(frame, (resized_width, resized_height))
    pad_x = (target_width - resized_width) / 2
    pad_y = (target_height - resized_height) / 2
    left = int(round(pad_x - 0.1))
    right = target_width - resized_width - left
    top = int(round(pad_y - 0.1))
    bottom = target_height - resized_height - top
    padded = cv2.copyMakeBorder(
        resized,
        top,
        bottom,
        left,
        right,
        cv2.BORDER_CONSTANT,
        value=(114, 114, 114),
    )
    return padded, scale, left, top


def _onnx_detections(
    session,
    input_name: str,
    input_size: tuple[int, int],
    frame: np.ndarray,
    confidence_threshold: float,
):
    pipeline_start = time.perf_counter()
    padded, scale, pad_x, pad_y = _letterbox(frame, input_size)
    tensor = padded[:, :, ::-1].transpose(2, 0, 1)
    tensor = np.ascontiguousarray(tensor[None], dtype=np.float32) / 255.0
    inference_start = time.perf_counter()
    outputs = session.run(None, {input_name: tensor})
    inference_ms = (time.perf_counter() - inference_start) * 1000
    if not outputs:
        raise ValueError("ONNX face model returned no outputs")

    output = np.asarray(outputs[0])
    while output.ndim > 2 and output.shape[0] == 1:
        output = output[0]
    if output.ndim != 2:
        raise ValueError(
            f"Unsupported YOLO ONNX output shape {np.asarray(outputs[0]).shape}; "
            "expected raw YOLOv8 output or an Nx6 end-to-end output"
        )

    # Standard Ultralytics YOLOv8 face exports have [4 + classes, boxes].
    if (
        5 <= output.shape[0] <= 256
        and (
            (output.shape[0] < output.shape[1] and output.shape[1] != 6)
            or output.shape[1] < 5
        )
    ):
        output = output.T
    boxes = []
    scores = []
    if output.shape[1] == 6:
        # End-to-end exports return xyxy, confidence, class_id.
        for row in output:
            x1, y1, x2, y2, score, _class_id = row[:6]
            if score < confidence_threshold:
                continue
            boxes.append([x1, y1, x2 - x1, y2 - y1])
            scores.append(float(score))
    elif output.shape[1] >= 5:
        # Standard YOLOv8 raw output: cx, cy, width, height, class scores.
        for row in output:
            class_scores = row[4:]
            score = float(np.max(class_scores))
            if score < confidence_threshold:
                continue
            center_x, center_y, box_width, box_height = row[:4]
            boxes.append(
                [
                    float(center_x - box_width / 2),
                    float(center_y - box_height / 2),
                    float(box_width),
                    float(box_height),
                ]
            )
            scores.append(score)
    else:
        raise ValueError(f"Unsupported YOLO ONNX output shape {output.shape}")

    selected = cv2.dnn.NMSBoxes(
        boxes,
        scores,
        confidence_threshold,
        0.45,
    )
    detections = []
    frame_height, frame_width = frame.shape[:2]
    for index in np.asarray(selected).reshape(-1):
        x, y, width, height = boxes[int(index)]
        x1 = int(round((x - pad_x) / scale))
        y1 = int(round((y - pad_y) / scale))
        x2 = int(round((x + width - pad_x) / scale))
        y2 = int(round((y + height - pad_y) / scale))
        x1 = max(0, min(frame_width, x1))
        y1 = max(0, min(frame_height, y1))
        x2 = max(0, min(frame_width, x2))
        y2 = max(0, min(frame_height, y2))
        if x1 < x2 and y1 < y2:
            detections.append((x1, y1, x2, y2, scores[int(index)]))
    pipeline_ms = (time.perf_counter() - pipeline_start) * 1000
    return detections, inference_ms, pipeline_ms


def _detect(detector, input_name, input_size, frame, config, device):
    if config["backend"] == "onnxruntime":
        return _onnx_detections(
            detector,
            input_name,
            input_size,
            frame,
            config["confidence"],
        )
    pipeline_start = time.perf_counter()
    results = detector.predict(
        source=frame,
        conf=config["confidence"],
        imgsz=config["image_size"],
        device=device,
        verbose=False,
    )
    pipeline_ms = (time.perf_counter() - pipeline_start) * 1000
    detections = []
    if results and results[0].boxes is not None:
        for box in results[0].boxes:
            x1, y1, x2, y2 = (
                int(round(value))
                for value in box.xyxy[0].cpu().tolist()
            )
            detections.append(
                (x1, y1, x2, y2, float(box.conf[0].cpu().item()))
            )
    speed = results[0].speed if results else {}
    inference_ms = float(speed.get("inference", pipeline_ms))
    return detections, inference_ms, pipeline_ms


def _open_camera(camera_index: int, size: tuple[int, int]):
    try:
        from picamera2 import Picamera2
    except ImportError as exc:
        raise RuntimeError(
            "Picamera2 is required for camera capture; install/enable it on the Pi"
        ) from exc

    camera = Picamera2(camera_num=camera_index)
    try:
        camera_config = camera.create_video_configuration(
            main={"size": size, "format": "XBGR8888"},
            buffer_count=2,
        )
        camera.configure(camera_config)
        camera.start()
    except Exception:
        camera.close()
        raise
    return camera


def _open_video(source: str):
    capture = cv2.VideoCapture(source)
    if not capture.isOpened():
        capture.release()
        raise RuntimeError(f"Unable to open video source: {source}")
    return capture


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Show and benchmark the configured YOLO face detector."
    )
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument(
        "--source",
        help="Optional video file; by default frames are captured with Picamera2",
    )
    parser.add_argument(
        "--camera",
        type=int,
        default=0,
        help="Picamera2 camera index when using the camera (default: 0)",
    )
    parser.add_argument(
        "--size",
        type=int,
        nargs=2,
        metavar=("WIDTH", "HEIGHT"),
        default=(1280, 720),
        help="Picamera2 capture size (default: 1280 720)",
    )
    parser.add_argument(
        "--backend",
        choices=("ultralytics", "onnxruntime"),
        help="Override face_detector.backend from the config",
    )
    parser.add_argument("--model", type=Path, help="Override the configured .pt model path")
    parser.add_argument(
        "--onnx-model",
        type=Path,
        help="Override face_detector.onnx_model_path",
    )
    parser.add_argument("--confidence", type=float)
    parser.add_argument("--image-size", type=int)
    parser.add_argument("--device", default="cpu", help="Ultralytics device (default: cpu)")
    args = parser.parse_args()

    try:
        config = _load_detector_config(args.config)
        if args.backend:
            config["backend"] = args.backend
        if args.model:
            config["model_path"] = args.model.expanduser()
            if not config["model_path"].is_absolute():
                config["model_path"] = args.model.resolve()
        if args.onnx_model:
            config["onnx_model_path"] = args.onnx_model.expanduser()
            if not config["onnx_model_path"].is_absolute():
                config["onnx_model_path"] = args.onnx_model.resolve()
        if args.confidence is not None:
            if not 0 < args.confidence <= 1:
                raise ValueError("--confidence must be in (0, 1]")
            config["confidence"] = args.confidence
        if args.image_size is not None:
            if args.image_size < 1:
                raise ValueError("--image-size must be positive")
            config["image_size"] = args.image_size

        detector, input_name, input_size = _open_detector(config)
        if args.size[0] < 1 or args.size[1] < 1:
            raise ValueError("--size dimensions must be positive")
        if args.source:
            capture = _open_video(args.source)
            camera = None
        else:
            camera = _open_camera(args.camera, tuple(args.size))
            capture = None
    except (FileNotFoundError, ImportError, RuntimeError, ValueError) as exc:
        print(f"Unable to start face detector benchmark: {exc}", file=sys.stderr)
        return 1

    print(
        f"Backend: {config['backend']} | confidence: {config['confidence']:.2f} | "
        f"model: {config['onnx_model_path'] if config['backend'] == 'onnxruntime' else config['model_path']} | "
        f"source: {'video ' + args.source if args.source else f'Picamera2 camera {args.camera}'}",
        flush=True,
    )
    frame_times = deque(maxlen=30)
    last_inference_ms = 0.0
    last_pipeline_ms = 0.0
    last_detections = []

    try:
        while True:
            frame_start = time.perf_counter()
            if camera is not None:
                camera_frame = camera.capture_array("main")
                # The XBGR8888 stream is exposed as RGBA bytes on the Pi's little-endian CPU.
                frame = cv2.cvtColor(camera_frame, cv2.COLOR_RGBA2BGR)
                ok = frame is not None
            else:
                ok, frame = capture.read()
            if not ok or frame is None:
                print("Frame capture failed", file=sys.stderr, flush=True)
                break

            try:
                last_detections, last_inference_ms, last_pipeline_ms = _detect(
                    detector,
                    input_name,
                    input_size,
                    frame,
                    config,
                    args.device,
                )
            except Exception as exc:
                print(f"Face detector inference failed: {exc}", file=sys.stderr)
                break

            frame_times.append(frame_start)
            fps = (
                (len(frame_times) - 1) / (frame_times[-1] - frame_times[0])
                if len(frame_times) > 1 and frame_times[-1] > frame_times[0]
                else 0.0
            )
            for x1, y1, x2, y2, score in last_detections:
                cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 220, 0), 2)
                cv2.putText(
                    frame,
                    f"face {score:.2f}",
                    (x1, max(18, y1 - 6)),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.55,
                    (0, 220, 0),
                    2,
                    cv2.LINE_AA,
                )
            overlay = [
                f"FPS: {fps:.1f}",
                f"Inference: {last_inference_ms:.1f} ms",
                f"Detector pipeline: {last_pipeline_ms:.1f} ms",
                f"Faces: {len(last_detections)}",
                "Press q or Esc to quit",
            ]
            for line_number, text in enumerate(overlay):
                cv2.putText(
                    frame,
                    text,
                    (12, 24 + line_number * 24),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.62,
                    (0, 255, 255),
                    2,
                    cv2.LINE_AA,
                )
            cv2.imshow("YOLO face detector benchmark", frame)
            key = cv2.waitKey(1) & 0xFF
            if key in (ord("q"), 27):
                break
    finally:
        if capture is not None:
            capture.release()
        if camera is not None:
            camera.stop()
            camera.close()
        cv2.destroyAllWindows()

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
