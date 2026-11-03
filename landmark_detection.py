import cv2
import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision
import numpy as np
import time

# 1. Path to your downloaded model file
# Download from: https://googleapis.com
MODEL_PATH = 'face_landmarker.task'
CAMERA_INDEX = "video.mp4"

# 2. Configure the Face Landmarker Options for Live Stream Mode
options = vision.FaceLandmarkerOptions(
    base_options=python.BaseOptions(model_asset_path=MODEL_PATH),
    running_mode=vision.RunningMode.LIVE_STREAM,
    num_faces=1,
    output_face_blendshapes=False,
    output_facial_transformation_matrixes=False,
    # This callback handles the asynchronous detection results from the live stream
    result_callback=lambda result, output_image, timestamp_ms: save_result(result)
)

# Global variable to hold the latest landmark results
latest_result = None

def save_result(result):
    global latest_result
    latest_result = result

# 3. Open webcam stream
cap = cv2.VideoCapture(CAMERA_INDEX)
if not cap.isOpened():
    print("Error: Could not open webcam.")
    exit()

# Optimize resolution for your performance
cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

p_time = 0

# 4. Initialize the Landmarker
with vision.FaceLandmarker.create_from_options(options) as landmarker:
    print("Starting face mesh video loop using Tasks API. Press 'q' to quit.")

    while cap.isOpened():
        success, frame = cap.read()
        if not success:
            continue

        frame = cv2.flip(frame, 1)
        h, w, _ = frame.shape

        # Convert frame to MediaPipe Image format
        cv_image = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=cv_image)

        # Send frame to the landmarker with a precise microsecond timestamp
        timestamp = int(time.time() * 1000)
        landmarker.detect_async(mp_image, timestamp)

        # 5. Draw the landmarks manually if a result is available
        if latest_result and latest_result.face_landmarks:
            for face_landmarks in latest_result.face_landmarks:
                for landmark in face_landmarks:
                    # Convert normalized 0.0 - 1.0 coordinates to pixel positions
                    cx, cy = int(landmark.x * w), int(landmark.y * h)
                    # Draw a tiny dot for each landmark
                    cv2.circle(frame, (cx, cy), 1, (0, 255, 0), -1)

        # Calculate and overlay real-time FPS
        c_time = time.time()
        fps = 1 / (c_time - p_time) if (c_time - p_time) > 0 else 0
        p_time = c_time
        cv2.putText(frame, f'FPS: {int(fps)}', (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)

        cv2.imshow('MediaPipe Face Mesh Live', frame)

        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

cap.release()
cv2.destroyAllWindows()
