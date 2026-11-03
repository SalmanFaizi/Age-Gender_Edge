import argparse
import json
import time
from contextlib import asynccontextmanager
from datetime import datetime
from io import BytesIO
from pathlib import Path
from threading import Lock

import cv2
import numpy as np
import onnxruntime as ort
import requests
import torch
import uvicorn
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from openpyxl import Workbook, load_workbook
from transformers import AutoModelForImageClassification


BASE_DIR = Path(__file__).resolve().parent
DEFAULT_MODEL = BASE_DIR / "mivolo_v2_multitask.onnx"
DEFAULT_SOURCE = BASE_DIR / "2026-10-30" / "predictions.xlsx"
DEFAULT_OUTPUTS = {
    "onnx": BASE_DIR / "2026-10-30" / "predictions_onnx_replay.xlsx",
    "pytorch": BASE_DIR / "2026-10-30" / "predictions_pytorch_replay.xlsx",
}
DEFAULT_IMAGES_DIR = BASE_DIR / "prediction_images"
MODEL_ID = "iitolstykh/mivolo_v2"
NUM_THREADS = 2
IMAGE_SIZE = 384
IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)
MIN_AGE = 0.0
MAX_AGE = 122.0
AVG_AGE = 61.0
GENDER_LABELS = ("male", "female")

model_session = None
torch_model = None
backend = "onnx"
inference_lock = Lock()


@asynccontextmanager
async def lifespan(_: FastAPI):
    global model_session, torch_model
    if backend == "onnx":
        options = ort.SessionOptions()
        options.intra_op_num_threads = NUM_THREADS
        model_session = ort.InferenceSession(
            str(DEFAULT_MODEL),
            sess_options=options,
            providers=["CPUExecutionProvider"],
        )
        inputs = model_session.get_inputs()
        outputs = {output.name for output in model_session.get_outputs()}
        if len(inputs) != 1 or inputs[0].shape != [1, 6, IMAGE_SIZE, IMAGE_SIZE]:
            raise RuntimeError(f"Unexpected ONNX model input contract: {[item.shape for item in inputs]}")
        if {"gender_logits", "age_output"} - outputs:
            raise RuntimeError(f"ONNX model is missing required outputs: {outputs}")
    else:
        torch.set_num_threads(NUM_THREADS)
        torch_model = AutoModelForImageClassification.from_pretrained(
            MODEL_ID,
            trust_remote_code=True,
            torch_dtype=torch.float32,
            local_files_only=True,
        ).to(torch.device("cpu"))
        torch_model.eval()
    try:
        yield
    finally:
        model_session = None
        torch_model = None


app = FastAPI(title="MiVOLO Replay Benchmark", lifespan=lifespan)


def _parse_bbox(value: str, width: int, height: int, label: str, optional: bool = False):
    if optional and not value.strip():
        return None
    try:
        bbox = json.loads(value)
    except json.JSONDecodeError as exc:
        raise HTTPException(status_code=422, detail=f"{label} must be a JSON array of four integers") from exc
    if (
        not isinstance(bbox, list)
        or len(bbox) != 4
        or any(type(coord) is not int for coord in bbox)
    ):
        raise HTTPException(status_code=422, detail=f"{label} must be a JSON array of four integers")
    x1, y1, x2, y2 = bbox
    if x1 < 0 or y1 < 0 or x2 > width or y2 > height or x1 >= x2 or y1 >= y2:
        raise HTTPException(
            status_code=422,
            detail=f"{label} must be a non-empty [x1, y1, x2, y2] box within {width}x{height}",
        )
    return x1, y1, x2, y2


def _prepare_crop(crop: np.ndarray) -> np.ndarray:
    crop_height, crop_width = crop.shape[:2]
    scale = min(IMAGE_SIZE / crop_width, IMAGE_SIZE / crop_height)
    resized_width = round(crop_width * scale)
    resized_height = round(crop_height * scale)
    resized = cv2.resize(crop, (resized_width, resized_height), interpolation=cv2.INTER_LINEAR)

    canvas = np.zeros((IMAGE_SIZE, IMAGE_SIZE, 3), dtype=np.uint8)
    left = (IMAGE_SIZE - resized_width) // 2
    top = (IMAGE_SIZE - resized_height) // 2
    canvas[top : top + resized_height, left : left + resized_width] = resized

    rgb = cv2.cvtColor(canvas, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
    normalized = (rgb - IMAGENET_MEAN) / IMAGENET_STD
    return np.ascontiguousarray(normalized.transpose(2, 0, 1), dtype=np.float32)


@app.get("/health")
def health():
    loaded = model_session is not None if backend == "onnx" else torch_model is not None
    return {"ready": loaded, "backend": backend}


@app.post("/predict")
def predict(
    image: UploadFile = File(..., description="Original frame image"),
    body_bbox: str = Form(..., description="Body box as JSON: [x1, y1, x2, y2]"),
    face_bbox: str = Form("", description="Face box as JSON, or blank if there is no detected face"),
    track_id: str = Form(""),
):
    request_start = time.perf_counter()
    encoded_image = np.frombuffer(image.file.read(), dtype=np.uint8)
    frame = cv2.imdecode(encoded_image, cv2.IMREAD_COLOR)
    image.file.close()
    if frame is None:
        raise HTTPException(status_code=400, detail="Uploaded file is not a valid image")

    height, width = frame.shape[:2]
    parsed_body = _parse_bbox(body_bbox, width, height, "body_bbox")
    parsed_face = _parse_bbox(face_bbox, width, height, "face_bbox", optional=True)
    bx1, by1, bx2, by2 = parsed_body
    body_crop = frame[by1:by2, bx1:bx2]
    face_crop = (
        frame[parsed_face[1] : parsed_face[3], parsed_face[0] : parsed_face[2]]
        if parsed_face is not None
        else np.zeros_like(body_crop)
    )

    preprocessing_start = time.perf_counter()
    face_input = _prepare_crop(face_crop)
    body_input = _prepare_crop(body_crop)
    model_input = np.concatenate((face_input, body_input), axis=0)[None, ...]
    preprocessing_seconds = time.perf_counter() - preprocessing_start

    torch_input = torch.from_numpy(model_input) if backend == "pytorch" else None
    inference_start = time.perf_counter()
    if backend == "onnx":
        if model_session is None:
            raise HTTPException(status_code=503, detail="ONNX model is not initialized")
        input_name = model_session.get_inputs()[0].name
        with inference_lock:
            outputs = model_session.run(None, {input_name: model_input})
        output_by_name = {
            output.name: value
            for output, value in zip(model_session.get_outputs(), outputs)
        }
        gender_logits = np.asarray(output_by_name["gender_logits"], dtype=np.float64).reshape(-1)
        if gender_logits.size != len(GENDER_LABELS):
            raise HTTPException(status_code=500, detail="ONNX model returned an invalid gender-logit shape")
        gender_scores = np.exp(gender_logits - np.max(gender_logits))
        gender_probs = gender_scores / gender_scores.sum()
        gender_index = int(np.argmax(gender_probs))
        age_raw = float(np.asarray(output_by_name["age_output"]).reshape(-1)[0])
        age = age_raw * (MAX_AGE - MIN_AGE) + AVG_AGE
    else:
        if torch_model is None:
            raise HTTPException(status_code=503, detail="PyTorch model is not initialized")
        with inference_lock, torch.inference_mode():
            output = torch_model(concat_input=torch_input)
        gender_index = int(output.gender_class_idx[0].item())
        gender_probability = float(output.gender_probs[0].item())
        age = float(output.age_output[0].item())
    if backend == "onnx":
        gender_probability = float(np.asarray(gender_probs).reshape(-1)[gender_index])
    inference_seconds = time.perf_counter() - inference_start

    return {
        "track_id": track_id,
        "age": round(age, 2),
        "gender": GENDER_LABELS[gender_index],
        "gender_probability": gender_probability,
        "face_detected": parsed_face is not None,
        "face_bbox": list(parsed_face) if parsed_face is not None else None,
        "body_bbox": list(parsed_body),
        "preprocessing_seconds": round(preprocessing_seconds, 6),
        "inference_seconds": round(inference_seconds, 6),
        "server_processing_seconds": round(time.perf_counter() - request_start, 6),
    }


def _decode_box(value, label: str, optional: bool = False):
    if value is None or value == "":
        if optional:
            return None
        raise ValueError(f"Missing required {label}")
    try:
        box = json.loads(value) if isinstance(value, str) else value
    except json.JSONDecodeError as exc:
        raise ValueError(f"Invalid {label}: {value!r}") from exc
    if (
        not isinstance(box, list)
        or len(box) != 4
        or any(type(coord) is not int for coord in box)
    ):
        raise ValueError(f"Invalid {label}: expected four integer coordinates")
    return box


def _read_replay_rows(source: Path):
    workbook = load_workbook(source, read_only=False, data_only=True)
    try:
        if "Predictions" not in workbook.sheetnames:
            raise ValueError(f"{source} has no 'Predictions' sheet")
        worksheet = workbook["Predictions"]
        headers = [cell.value for cell in worksheet[1]]
        required = {"timestamp_utc", "body_bbox", "face_bbox", "track_id", "request_id"}
        missing = required - set(headers)
        if missing:
            raise ValueError(f"{source} is missing columns: {', '.join(sorted(missing))}")

        frame_column = headers.index("frame_image")
        frame_images = {}
        for image in worksheet._images:
            anchor = image.anchor
            if anchor._from.col == frame_column:
                frame_images[anchor._from.row + 1] = image._data()

        records = []
        for row_number, values in enumerate(
            worksheet.iter_rows(min_row=2, values_only=True),
            start=2,
        ):
            if not any(value is not None for value in values):
                continue
            record = dict(zip(headers, values))
            image_bytes = frame_images.get(row_number)
            if image_bytes is None:
                timestamp = datetime.fromisoformat(str(record["timestamp_utc"]))
                image_path = (
                    DEFAULT_IMAGES_DIR
                    / timestamp.date().isoformat()
                    / str(record["track_id"])
                    / str(record["request_id"])
                    / "frame.jpg"
                )
                if not image_path.is_file():
                    raise FileNotFoundError(
                        f"No embedded frame or saved frame image for workbook row {row_number}"
                    )
                image_bytes = image_path.read_bytes()

            body_box = _decode_box(record["body_bbox"], "body_bbox")
            face_box = _decode_box(record["face_bbox"], "face_bbox", optional=True)
            records.append(
                {
                    "row_number": row_number,
                    "record": record,
                    "body_bbox": body_box,
                    "face_bbox": face_box,
                    "image_bytes": image_bytes,
                }
            )
        return records
    finally:
        workbook.close()


def _send_prediction(client, url: str, item):
    record = item["record"]
    response = client.post(
        f"{url.rstrip('/')}/predict",
        data={
            "body_bbox": json.dumps(item["body_bbox"]),
            "face_bbox": json.dumps(item["face_bbox"]) if item["face_bbox"] is not None else "",
            "track_id": str(record.get("track_id") or ""),
        },
        files={"image": ("frame.jpg", item["image_bytes"], "image/jpeg")},
        timeout=120,
    )
    response.raise_for_status()
    return response.json()


def _result_headers(selected_backend):
    return [
        "source_row",
        "timestamp_utc",
        "track_id",
        "request_id",
        "body_bbox",
        "face_bbox",
        "original_age",
        "original_gender",
        "original_inference_seconds",
        f"{selected_backend}_age",
        f"{selected_backend}_gender",
        f"{selected_backend}_gender_probability",
        "age_delta",
        "gender_matches",
        f"{selected_backend}_preprocessing_seconds",
        f"{selected_backend}_inference_seconds",
        "http_round_trip_seconds",
        "server_processing_seconds",
        "status",
    ]


def replay(args):
    source = args.source.resolve()
    output = args.output.resolve()
    items = _read_replay_rows(source)
    if not items:
        raise ValueError(f"{source} contains no prediction rows")

    with requests.Session() as client:
        health = client.get(f"{args.url.rstrip('/')}/health", timeout=10)
        health.raise_for_status()
        if not health.json().get("ready"):
            raise RuntimeError(f"The {args.backend} benchmark server is not ready")
        if health.json().get("backend") != args.backend:
            raise RuntimeError(
                f"Server backend is {health.json().get('backend')!r}, expected {args.backend!r}"
            )

        workbook = Workbook()
        worksheet = workbook.active
        worksheet.title = f"{args.backend.title()} Replay"
        worksheet.append(_result_headers(args.backend))
        completed = []
        for index, item in enumerate(items, start=1):
            source_record = item["record"]
            start = time.perf_counter()
            try:
                prediction = _send_prediction(client, args.url, item)
                round_trip = time.perf_counter() - start
                original_time = source_record.get("inference_seconds")
                original_time = float(original_time) if original_time is not None else None
                original_age = source_record.get("age")
                result_row = [
                    item["row_number"],
                    source_record.get("timestamp_utc"),
                    source_record.get("track_id"),
                    source_record.get("request_id"),
                    json.dumps(item["body_bbox"]),
                    json.dumps(item["face_bbox"]) if item["face_bbox"] is not None else "",
                    original_age,
                    source_record.get("gender"),
                    original_time,
                    prediction["age"],
                    prediction["gender"],
                    prediction["gender_probability"],
                    round(float(prediction["age"]) - float(original_age), 2)
                    if original_age is not None
                    else None,
                    prediction["gender"] == source_record.get("gender"),
                    prediction["preprocessing_seconds"],
                    prediction["inference_seconds"],
                    round(round_trip, 6),
                    prediction["server_processing_seconds"],
                    "ok",
                ]
                worksheet.append(result_row)
                completed.append(
                    {
                        "original": original_time,
                        "inference": prediction["inference_seconds"],
                        "round_trip": round_trip,
                    }
                )
                print(
                    f"{index}/{len(items)} row={item['row_number']} "
                    f"track={source_record.get('track_id')} "
                    f"old={original_time if original_time is not None else 'n/a'}s "
                    f"{args.backend}={prediction['inference_seconds']:.3f}s "
                    f"http={round_trip:.3f}s "
                    f"age={prediction['age']:.2f} gender={prediction['gender']}",
                    flush=True,
                )
            except requests.RequestException as exc:
                round_trip = time.perf_counter() - start
                message = str(exc)
                if exc.response is not None:
                    message = f"HTTP {exc.response.status_code}: {exc.response.text}"
                worksheet.append(
                    [
                        item["row_number"],
                        source_record.get("timestamp_utc"),
                        source_record.get("track_id"),
                        source_record.get("request_id"),
                        json.dumps(item["body_bbox"]),
                        json.dumps(item["face_bbox"]) if item["face_bbox"] is not None else "",
                        source_record.get("age"),
                        source_record.get("gender"),
                        source_record.get("inference_seconds"),
                        None,
                        None,
                        None,
                        None,
                        None,
                        None,
                        None,
                        round(round_trip, 6),
                        None,
                        message,
                    ]
                )
                print(
                    f"{index}/{len(items)} row={item['row_number']} failed: {message}",
                    flush=True,
                )
            if index % 10 == 0:
                output.parent.mkdir(parents=True, exist_ok=True)
                workbook.save(output)
        output.parent.mkdir(parents=True, exist_ok=True)
        workbook.save(output)
        workbook.close()

    if completed:
        model_times = [item["inference"] for item in completed]
        round_trips = [item["round_trip"] for item in completed]
        old_times = [item["original"] for item in completed if item["original"] is not None]
        print(f"\nSuccessful predictions: {len(completed)}/{len(items)}")
        print(
            f"{args.backend.title()} inference: mean {np.mean(model_times):.3f}s, "
            f"median {np.median(model_times):.3f}s, min {np.min(model_times):.3f}s, "
            f"max {np.max(model_times):.3f}s"
        )
        print(
            f"HTTP round trip: mean {np.mean(round_trips):.3f}s, "
            f"median {np.median(round_trips):.3f}s"
        )
        if old_times:
            print(
                f"Workbook PyTorch baseline: mean {np.mean(old_times):.3f}s, "
                f"median {np.median(old_times):.3f}s"
            )
    print(f"Replay results saved to: {output}")


def main():
    parser = argparse.ArgumentParser(
        description="Serve MiVOLO inference or replay a predictions workbook through the API."
    )
    subparsers = parser.add_subparsers(dest="command", required=True)
    serve_parser = subparsers.add_parser("serve", help="Start the local FastAPI inference server.")
    serve_parser.add_argument("--host", default="127.0.0.1")
    serve_parser.add_argument("--port", type=int, default=8765)
    serve_parser.add_argument("--backend", choices=("onnx", "pytorch"), default="onnx")
    replay_parser = subparsers.add_parser("replay", help="Replay workbook frames and boxes over HTTP.")
    replay_parser.add_argument("--backend", choices=("onnx", "pytorch"), default="onnx")
    replay_parser.add_argument("--source", type=Path, default=DEFAULT_SOURCE)
    replay_parser.add_argument("--output", type=Path)
    replay_parser.add_argument("--url", default="http://127.0.0.1:8765")
    args = parser.parse_args()
    if args.command == "serve":
        global backend
        backend = args.backend
        uvicorn.run(app, host=args.host, port=args.port)
    else:
        if args.output is None:
            args.output = DEFAULT_OUTPUTS[args.backend]
        replay(args)


if __name__ == "__main__":
    main()
