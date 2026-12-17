import random
import time
from pathlib import Path

import cv2
import mediapipe as mp
import numpy as np

from mediapipe.tasks import python
from mediapipe.tasks.python import vision


# Configuration
DATA_DIR = Path("data/raw_images")
MODEL_PATH = Path("models/hand_landmarker.task")
OUTPUT_DIR = Path("output")

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}

EXPECTED_CLASS_COUNT = 36
TEST_RATIO = 0.20
RANDOM_SEED = 42

MAX_IMAGE_DIM = 640
PROGRESS_INTERVAL = 500
MIN_DETECTION_CONFIDENCE = 0.5

LANDMARK_COUNT = 21
VALUES_PER_LANDMARK = 3
HAND_FEATURE_SIZE = LANDMARK_COUNT * VALUES_PER_LANDMARK + 1
MAX_HANDS = 2
FEATURE_SIZE = HAND_FEATURE_SIZE * MAX_HANDS


def collect_dataset():
    """Collect image paths from each class folder."""

    if not DATA_DIR.exists():
        raise FileNotFoundError(f"Dataset directory not found: {DATA_DIR}")

    class_dirs = sorted(
        (path for path in DATA_DIR.iterdir() if path.is_dir()),
        key=lambda path: path.name
    )

    if not class_dirs:
        raise RuntimeError("No class directories found.")

    dataset = {}

    for class_dir in class_dirs:
        images = sorted(
            path for path in class_dir.rglob("*")
            if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS
        )

        if images:
            dataset[class_dir.name] = images

    if not dataset:
        raise RuntimeError("No images found in raw_images.")

    if len(dataset) != EXPECTED_CLASS_COUNT:
        raise RuntimeError(
            f"Expected {EXPECTED_CLASS_COUNT} class folders, "
            f"but found {len(dataset)}: {sorted(dataset)}"
        )

    return dataset


def split_dataset(dataset):
    """Create a reproducible, per-class train/test split."""

    rng = random.Random(RANDOM_SEED)
    train_paths = []
    test_paths = []

    for label, class_images in dataset.items():
        images = class_images.copy()
        rng.shuffle(images)

        if len(images) < 2:
            raise RuntimeError(f"Class {label} has fewer than 2 images.")

        test_count = max(1, round(len(images) * TEST_RATIO))
        test_count = min(test_count, len(images) - 1)

        test_paths.extend((path, label) for path in images[:test_count])
        train_paths.extend((path, label) for path in images[test_count:])

    rng.shuffle(train_paths)
    rng.shuffle(test_paths)

    return train_paths, test_paths


def resize_image(image):
    """Downsize an image while preserving its aspect ratio."""

    height, width = image.shape[:2]
    longest_side = max(height, width)

    if longest_side > MAX_IMAGE_DIM:
        scale = MAX_IMAGE_DIM / longest_side
        new_size = (int(width * scale), int(height * scale))

        image = cv2.resize(
            image,
            new_size,
            interpolation=cv2.INTER_AREA
        )

    return image


def normalize_landmarks(hand_landmarks, image_width, image_height):
    """
    Convert one hand's landmarks into 63 wrist-relative,
    scale-normalised coordinate values.
    """

    points = np.asarray(
        [
            [
                landmark.x * image_width,
                landmark.y * image_height,
                landmark.z * image_width
            ]
            for landmark in hand_landmarks
        ],
        dtype=np.float32
    )

    if points.shape != (LANDMARK_COUNT, VALUES_PER_LANDMARK):
        return None

    # Use the wrist (landmark 0) as the origin.
    points -= points[0].copy()

    # Scale using the wrist-to-middle-finger MCP distance.
    palm_size = np.linalg.norm(points[9])

    if not np.isfinite(palm_size) or palm_size < 1e-6:
        return None

    points /= palm_size

    if not np.all(np.isfinite(points)):
        return None

    return points.reshape(-1)


def hand_image_position(hand_landmarks):
    """Return the hand's average horizontal image coordinate."""

    return float(np.mean([landmark.x for landmark in hand_landmarks]))


def extract_features(image_path, detector):
    """
    Extract a 128-value feature vector.

    Each hand occupies one 64-value block. For two detected hands,
    blocks are ordered from left to right in the original image.
    A single detected hand always occupies the first block.
    """

    image = cv2.imread(str(image_path))

    if image is None:
        return None

    image = resize_image(image)
    height, width = image.shape[:2]

    rgb_image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    mp_image = mp.Image(
        image_format=mp.ImageFormat.SRGB,
        data=rgb_image
    )

    result = detector.detect(mp_image)

    features = np.zeros(FEATURE_SIZE, dtype=np.float32)

    if not result.hand_landmarks:
        return features

    # Sort by horizontal image position instead of relying on
    # MediaPipe's returned list order or handedness classification.
    detected_hands = sorted(
        result.hand_landmarks,
        key=hand_image_position
    )

    valid_hand_features = []

    for landmarks in detected_hands[:MAX_HANDS]:
        normalized = normalize_landmarks(landmarks, width, height)

        if normalized is None:
            continue

        hand_features = np.zeros(HAND_FEATURE_SIZE, dtype=np.float32)
        hand_features[:LANDMARK_COUNT * VALUES_PER_LANDMARK] = normalized
        hand_features[-1] = 1.0
        valid_hand_features.append(hand_features)

    # Keep a valid single hand in slot 0. For two hands, preserve
    # the left-to-right ordering established above.
    for slot, hand_features in enumerate(valid_hand_features[:MAX_HANDS]):
        start = slot * HAND_FEATURE_SIZE
        features[start:start + HAND_FEATURE_SIZE] = hand_features

    return features


def process_split(paths, detector, split_name, class_to_idx):
    """Extract features and labels for one dataset split."""

    all_features = []
    all_labels = []

    total = len(paths)
    detected_images = 0
    two_hand_images = 0
    failed_reads = 0

    start_time = time.time()

    for index, (image_path, label) in enumerate(paths, start=1):
        features = extract_features(image_path, detector)

        if features is None:
            failed_reads += 1
        else:
            all_features.append(features)
            all_labels.append(class_to_idx[label])

            first_present = features[HAND_FEATURE_SIZE - 1] == 1.0
            second_present = features[2 * HAND_FEATURE_SIZE - 1] == 1.0

            if first_present or second_present:
                detected_images += 1

            if first_present and second_present:
                two_hand_images += 1

        if index % PROGRESS_INTERVAL == 0 or index == total:
            elapsed = time.time() - start_time
            speed = index / elapsed if elapsed > 0 else 0.0
            eta = (total - index) / speed if speed > 0 else 0.0
            processed = index - failed_reads
            detection_rate = detected_images / max(1, processed) * 100

            print(
                f"[{split_name}] {index}/{total} | "
                f"Images with hands: {detected_images}/{processed} "
                f"({detection_rate:.2f}%) | "
                f"Two-hand images: {two_hand_images} | "
                f"Unreadable: {failed_reads} | "
                f"{speed:.2f} images/sec | ETA: {eta:.1f}s"
            )

    return (
        np.asarray(all_features, dtype=np.float32).reshape(-1, FEATURE_SIZE),
        np.asarray(all_labels, dtype=np.int64),
        detected_images,
        two_hand_images,
        failed_reads
    )


def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    if not MODEL_PATH.exists():
        raise FileNotFoundError(f"MediaPipe model not found: {MODEL_PATH}")

    print("=" * 64)
    print("TWO-HAND ASL DATASET PREPARATION")
    print("=" * 64)

    dataset = collect_dataset()
    classes = sorted(dataset)

    class_to_idx = {
        label: index
        for index, label in enumerate(classes)
    }

    print(f"Classes: {len(classes)}")
    print(f"Total source images: {sum(len(images) for images in dataset.values())}")

    for label in classes:
        print(f"  {label}: {len(dataset[label])} images")

    # Split original images before feature extraction to avoid
    # augmentation or feature-level leakage between train and test.
    train_paths, test_paths = split_dataset(dataset)

    print("\nDataset split:")
    print(f"  Training: {len(train_paths)}")
    print(f"  Testing:  {len(test_paths)}")

    base_options = python.BaseOptions(model_asset_path=str(MODEL_PATH))

    options = vision.HandLandmarkerOptions(
        base_options=base_options,
        running_mode=vision.RunningMode.IMAGE,
        num_hands=MAX_HANDS,
        min_hand_detection_confidence=MIN_DETECTION_CONFIDENCE,
        min_hand_presence_confidence=0.5,
        min_tracking_confidence=0.5
    )

    with vision.HandLandmarker.create_from_options(options) as detector:
        print("\nProcessing training images...")
        (
            train_features,
            train_labels,
            train_detected,
            train_two_hand,
            train_failed
        ) = process_split(train_paths, detector, "TRAIN", class_to_idx)

        print("\nProcessing testing images...")
        (
            test_features,
            test_labels,
            test_detected,
            test_two_hand,
            test_failed
        ) = process_split(test_paths, detector, "TEST", class_to_idx)

    np.save(OUTPUT_DIR / "train_features.npy", train_features)
    np.save(OUTPUT_DIR / "train_labels.npy", train_labels)
    np.save(OUTPUT_DIR / "test_features.npy", test_features)
    np.save(OUTPUT_DIR / "test_labels.npy", test_labels)
    np.save(OUTPUT_DIR / "classes.npy", np.asarray(classes))

    print("\n" + "=" * 64)
    print("DATASET PREPARATION COMPLETE")
    print("=" * 64)
    print(f"Training features: {train_features.shape}")
    print(f"Training labels:   {train_labels.shape}")
    print(f"Testing features:  {test_features.shape}")
    print(f"Testing labels:    {test_labels.shape}")

    print("\nDetection summary:")
    for name, detected, two_hand, failed, total in [
        ("Training", train_detected, train_two_hand, train_failed, len(train_paths)),
        ("Testing", test_detected, test_two_hand, test_failed, len(test_paths))
    ]:
        processed = total - failed
        rate = detected / max(1, processed) * 100
        print(
            f"{name}: {detected}/{processed} images with hands "
            f"({rate:.2f}%), {two_hand} with two hands, "
            f"{failed} unreadable images"
        )

    print(f"\nFeature layout: {MAX_HANDS} hand blocks x {HAND_FEATURE_SIZE} values")
    print(f"Saved files to: {OUTPUT_DIR.resolve()}")


if __name__ == "__main__":
    main()
