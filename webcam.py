import time
from collections import deque
from pathlib import Path

import cv2
import mediapipe as mp
import numpy as np
import tensorflow as tf

from mediapipe.tasks import python
from mediapipe.tasks.python import vision


# Configuration
MODEL_PATH = Path("models/asl_classifier.keras")
LANDMARKER_PATH = Path("models/hand_landmarker.task")
CLASSES_PATH = Path("output/classes.npy")

CAMERA_INDEX = 0
MAX_IMAGE_DIM = 640

CONFIDENCE_THRESHOLD = 0.60
SMOOTHING_FRAMES = 7

DETECTION_CONFIDENCE = 0.5
PRESENCE_CONFIDENCE = 0.5
TRACKING_CONFIDENCE = 0.5

LANDMARK_COUNT = 21
VALUES_PER_LANDMARK = 3
HAND_FEATURE_SIZE = LANDMARK_COUNT * VALUES_PER_LANDMARK + 1
MAX_HANDS = 2
FEATURE_SIZE = HAND_FEATURE_SIZE * MAX_HANDS


HAND_CONNECTIONS = [
    (0, 1), (1, 2), (2, 3), (3, 4),
    (0, 5), (5, 6), (6, 7), (7, 8),
    (5, 9), (9, 10), (10, 11), (11, 12),
    (9, 13), (13, 14), (14, 15), (15, 16),
    (13, 17), (17, 18), (18, 19), (19, 20),
    (0, 17)
]


def load_model():
    print("Loading classifier...")

    for path, description in [
        (MODEL_PATH, "Classifier"),
        (LANDMARKER_PATH, "Hand landmarker"),
        (CLASSES_PATH, "Classes file")
    ]:
        if not path.exists():
            raise FileNotFoundError(f"{description} not found: {path}")

    model = tf.keras.models.load_model(MODEL_PATH)
    classes = np.load(CLASSES_PATH)

    print(f"Model loaded: {MODEL_PATH}")
    print(f"Classes: {classes.tolist()}")
    print(f"Input shape: {model.input_shape}")

    if model.input_shape[-1] != FEATURE_SIZE:
        raise ValueError(
            f"Expected {FEATURE_SIZE} input features, "
            f"but model expects {model.input_shape[-1]}. "
            "Regenerate the dataset and retrain the model."
        )

    if len(classes) != 36:
        raise ValueError(f"Expected 36 classes, received {len(classes)}.")

    return model, classes


def resize_frame(frame):
    """Downsize frames larger than the preprocessing limit."""

    height, width = frame.shape[:2]
    longest_side = max(height, width)

    if longest_side <= MAX_IMAGE_DIM:
        return frame

    scale = MAX_IMAGE_DIM / longest_side

    return cv2.resize(
        frame,
        (int(width * scale), int(height * scale)),
        interpolation=cv2.INTER_AREA
    )


def normalize_landmarks(landmarks, width, height):
    """Apply the same wrist-relative and scale normalisation as preprocessing."""

    points = np.asarray(
        [
            [
                landmark.x * width,
                landmark.y * height,
                landmark.z * width
            ]
            for landmark in landmarks
        ],
        dtype=np.float32
    )

    if points.shape != (LANDMARK_COUNT, VALUES_PER_LANDMARK):
        return None

    points -= points[0].copy()

    scale = np.linalg.norm(points[9])

    if not np.isfinite(scale) or scale < 1e-6:
        return None

    points /= scale

    if not np.all(np.isfinite(points)):
        return None

    return points.reshape(-1)


def hand_image_position(landmarks):
    """Return the average horizontal image coordinate of a detected hand."""

    return float(np.mean([landmark.x for landmark in landmarks]))


def extract_features(result, width, height):
    """
    Build the same 128-value representation used during training.

    Two hands are ordered left-to-right in the original camera frame.
    A single valid hand occupies slot 0; unused slots remain zero-filled.
    """

    features = np.zeros(FEATURE_SIZE, dtype=np.float32)

    if not result.hand_landmarks:
        return None, 0

    detected_hands = sorted(
        result.hand_landmarks,
        key=hand_image_position
    )

    valid_hands = []

    for landmarks in detected_hands[:MAX_HANDS]:
        normalized = normalize_landmarks(landmarks, width, height)

        if normalized is None:
            continue

        hand_features = np.zeros(HAND_FEATURE_SIZE, dtype=np.float32)
        hand_features[:LANDMARK_COUNT * VALUES_PER_LANDMARK] = normalized
        hand_features[-1] = 1.0
        valid_hands.append(hand_features)

    for slot, hand_features in enumerate(valid_hands[:MAX_HANDS]):
        start = slot * HAND_FEATURE_SIZE
        features[start:start + HAND_FEATURE_SIZE] = hand_features

    if not valid_hands:
        return None, 0

    return features, len(valid_hands)


def draw_landmarks(frame, result):
    """Draw detected landmarks on the horizontally mirrored display frame."""

    height, width = frame.shape[:2]

    for landmarks in result.hand_landmarks:
        points = []

        for landmark in landmarks:
            x = int((1.0 - landmark.x) * width)
            y = int(landmark.y * height)
            points.append((x, y))

        for start, end in HAND_CONNECTIONS:
            cv2.line(
                frame,
                points[start],
                points[end],
                (80, 220, 100),
                2
            )

        for point in points:
            cv2.circle(frame, point, 4, (0, 150, 255), -1)


def draw_prediction(frame, probability_history, classes, hand_count):
    """Display the smoothed class prediction and confidence."""

    height, width = frame.shape[:2]

    average_probabilities = np.mean(probability_history, axis=0)
    predicted_index = int(np.argmax(average_probabilities))
    confidence = float(average_probabilities[predicted_index])

    if confidence < CONFIDENCE_THRESHOLD:
        label = "Uncertain"
        color = (0, 165, 255)
    else:
        label = str(classes[predicted_index])
        color = (0, 255, 0)

    cv2.rectangle(frame, (10, 10), (width - 10, 125), (30, 30, 30), -1)

    cv2.putText(
        frame,
        f"Prediction: {label}",
        (25, 55),
        cv2.FONT_HERSHEY_SIMPLEX,
        1.0,
        color,
        2
    )

    cv2.putText(
        frame,
        f"Confidence: {confidence * 100:.2f}%",
        (25, 90),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.65,
        (255, 255, 255),
        2
    )

    cv2.putText(
        frame,
        f"Hands detected: {hand_count}",
        (25, 115),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.45,
        (220, 220, 220),
        1
    )


def main():
    model, classes = load_model()

    base_options = python.BaseOptions(
        model_asset_path=str(LANDMARKER_PATH)
    )

    options = vision.HandLandmarkerOptions(
        base_options=base_options,
        running_mode=vision.RunningMode.VIDEO,
        num_hands=MAX_HANDS,
        min_hand_detection_confidence=DETECTION_CONFIDENCE,
        min_hand_presence_confidence=PRESENCE_CONFIDENCE,
        min_tracking_confidence=TRACKING_CONFIDENCE
    )

    landmarker = vision.HandLandmarker.create_from_options(options)
    camera = cv2.VideoCapture(CAMERA_INDEX)

    if not camera.isOpened():
        landmarker.close()
        raise RuntimeError(f"Could not open webcam {CAMERA_INDEX}.")

    camera.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
    camera.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)

    prediction_history = deque(maxlen=SMOOTHING_FRAMES)

    previous_time = time.perf_counter()
    frame_count = 0
    fps = 0.0

    print("\nWebcam started.")
    print("Press Q or ESC to exit.")
    print("Press C to clear prediction history.\n")

    try:
        while True:
            success, frame = camera.read()

            if not success:
                print("Failed to read webcam frame.")
                break

            # Detect on the original frame. Only the display is mirrored.
            frame = resize_frame(frame)
            height, width = frame.shape[:2]

            rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            mp_image = mp.Image(
                image_format=mp.ImageFormat.SRGB,
                data=rgb_frame
            )

            timestamp_ms = time.monotonic_ns() // 1_000_000

            result = landmarker.detect_for_video(mp_image, timestamp_ms)

            display_frame = cv2.flip(frame, 1)
            draw_landmarks(display_frame, result)

            features, hand_count = extract_features(result, width, height)

            if features is not None:
                probabilities = model.predict(
                    features.reshape(1, -1),
                    verbose=0
                )[0]

                prediction_history.append(probabilities)

                draw_prediction(
                    display_frame,
                    prediction_history,
                    classes,
                    hand_count
                )
            else:
                prediction_history.clear()

            frame_count += 1
            current_time = time.perf_counter()
            elapsed = current_time - previous_time

            if elapsed >= 1.0:
                fps = frame_count / elapsed
                frame_count = 0
                previous_time = current_time

            cv2.putText(
                display_frame,
                f"FPS: {fps:.1f}",
                (width - 150, height - 20),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (255, 255, 255),
                2
            )

            cv2.putText(
                display_frame,
                "Q: Quit | C: Clear",
                (15, height - 20),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                (255, 255, 255),
                1
            )

            cv2.imshow("ASL Hand Sign Recognition", display_frame)

            key = cv2.waitKey(1) & 0xFF

            if key == ord("q") or key == 27:
                break
            if key == ord("c"):
                prediction_history.clear()

    finally:
        camera.release()
        landmarker.close()
        cv2.destroyAllWindows()
        print("\nWebcam stopped.")


if __name__ == "__main__":
    main()
