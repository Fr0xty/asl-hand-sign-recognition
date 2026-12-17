# ASL Hand Sign Recognition

A static American Sign Language (ASL) alphabet and digit recognition system built with Python, MediaPipe and TensorFlow. MediaPipe extracts hand landmarks from images, and a fully connected neural network classifies the resulting features. The webcam application supports signs represented by either one hand or two hands.

## Overview

The classifier covers 36 classes:

- **Letters:** A–Z (26 classes)
- **Digits:** 0–9 (10 classes)

The project uses landmark-based features instead of passing complete images directly to the neural network. MediaPipe detects up to two hands and extracts 21 landmarks per hand. Each hand is represented by 64 values, giving the classifier a 128-value input for every image.

The same classifier handles all 36 classes. It does not use separate models for one-handed and two-handed signs.

| File | Purpose |
|---|---|
| `prepare_dataset.py` | Reads raw images, extracts up to two hands, and saves feature and label arrays. |
| `train_classifier.py` | Trains the 36-class neural network, evaluates test variants, and saves the model and results. |
| `webcam.py` | Runs real-time one-hand and two-hand recognition using a webcam. |

## Dataset

This project uses the **ASL-HG: American Sign Language Hand Gesture Image Dataset**, obtained from Mendeley Data.

- Dataset: https://data.mendeley.com/datasets/j4y5w2c8w9/1
- DOI: https://doi.org/10.17632/j4y5w2c8w9.1

The dataset contains 36,000 JPG images across 36 classes, with 1,000 images per class. It covers the English alphabet (A–Z) and digits (0–9). The images were collected from 10 volunteers and include variation in backgrounds, lighting, hand orientation and distance.

The dataset provides raw and processed images. This project uses the raw images so that hand detection, landmark extraction and dataset splitting are performed by the project's own preprocessing pipeline.

### Dataset structure

Download the raw image archive from the Mendeley Data page and place the extracted class folders inside `data/raw_images/`.

```text
data/
└── raw_images/
    ├── A/
    │   ├── image_001.jpg
    │   └── ...
    ├── B/
    │   └── ...
    ├── ...
    ├── Z/
    │   └── ...
    ├── 0/
    │   └── ...
    ├── ...
    └── 9/
        └── ...
```

Each class folder must be directly inside `raw_images`. The folder names become the class labels. The preprocessing script expects 36 non-empty class folders.

### Dataset attribution

The dataset is published under the Creative Commons Attribution 4.0 International (CC BY 4.0) licence.

Pranto, M. F. I., Islam, M. R., Akbor, M. A., Ghosh, N., Alam, M. R., Chaki, S., and Masud, M. (2025). *ASL-HG: American Sign Language Hand Gesture Image Dataset*. Mendeley Data, Version 1. https://doi.org/10.17632/j4y5w2c8w9.1

Licence: https://creativecommons.org/licenses/by/4.0/

## Project structure

```text
asl-hand-sign-recognition/
│
├── data/
│   └── raw_images/
│       ├── A/
│       ├── B/
│       ├── ...
│       └── 9/
│
├── models/
│   ├── hand_landmarker.task
│   ├── asl_classifier.keras
│   └── best_model.keras
│
├── output/
│   ├── train_features.npy
│   ├── train_labels.npy
│   ├── test_features.npy
│   ├── test_labels.npy
│   └── classes.npy
│
├── results/
│   ├── evaluation.json
│   ├── classification_report.json
│   ├── training_history.png
│   └── confusion_matrix.png
│
├── prepare_dataset.py
├── train_classifier.py
├── webcam.py
├── requirements.txt
└── README.md
```

The `output/`, trained model and `results/` files are generated when the scripts run. They do not need to be committed to the repository.

## How it works

The workflow has three stages: dataset preparation, model training and webcam inference.

### Dataset preparation

`prepare_dataset.py` performs the following steps:

1. Reads supported image files recursively from each class folder. Supported formats are JPG, JPEG, PNG, BMP and WEBP.
2. Resizes images whose longest dimension exceeds 640 pixels, preserving the aspect ratio.
3. Splits the images within each class into training and testing subsets, using an 80/20 ratio and random seed 42.
4. Runs MediaPipe HandLandmarker with a maximum of two detected hands.
5. Extracts 21 three-dimensional landmarks from each detected hand.
6. Normalises each hand's landmarks relative to its wrist and palm size.
7. Stores each hand in a fixed 64-value feature block. A second block is used when another hand is detected.
8. Saves the feature arrays, integer labels and class names as NumPy files.

Images that cannot be read are skipped. Images that can be read but have no valid hand detection are retained as zero-filled feature vectors.

### Two-hand feature representation

Each detected hand is represented by 64 values:

| Values | Description |
|---|---|
| 0–62 | 21 landmarks × 3 coordinates (X, Y, Z) |
| 63 | Hand-presence indicator |

The complete image representation contains two 64-value blocks:

| Feature range | Description |
|---|---|
| 0–63 | First hand |
| 64–127 | Second hand |

The first block is used for a single detected hand. When two hands are detected, they are initially ordered from left to right in the original image. An unused hand block is filled with zeros.

The implementation uses image position to establish an initial order. It does not rely on MediaPipe's returned list order or handedness label. During training, the two feature blocks are also swapped as an augmentation, so the model learns that the two slots should not determine the class.

### Landmark normalisation

Each hand has 21 landmarks, with X, Y and Z coordinates.

The coordinates are converted into image-space values. The wrist landmark (landmark 0) becomes the origin, and all coordinates are divided by the Euclidean distance between the wrist and the middle-finger MCP landmark (landmark 9).

This reduces differences caused by hand position and hand size while retaining the hand's relative landmark configuration. It does not rotate the hand into a standard orientation.

### Dataset split

The preprocessing script splits images independently within each class:

| Subset | Images per class | Total images |
|---|---:|---:|
| Training | 800 | 28,800 |
| Testing | 200 | 7,200 |
| Total | 1,000 | 36,000 |

These are expected counts for the supplied dataset when all source images are readable. Unreadable images are skipped during feature extraction, so the saved arrays may contain fewer samples.

The split is performed before feature extraction and augmentation. It is an image-level split, not a participant-independent split.

### Training and augmentation

`train_classifier.py` further splits the original training features into training and validation subsets. The validation ratio is 15%, with stratification by class.

Four feature variants are generated for each training and validation sample:

1. **Original:** The extracted feature vector.
2. **Hand-slot swapped:** The first and second 64-value blocks are exchanged.
3. **Mirrored:** Each hand's local X coordinates are reflected, and the two blocks are reordered to retain the left-to-right convention.
4. **Mirrored and hand-slot swapped:** The mirrored representation with the two blocks exchanged.

All four variants retain the original class label. This teaches the classifier to tolerate changes in hand-slot order and horizontal orientation. It does not guarantee perfect invariance; the separate test evaluations measure how well the model handles these transformations.

The test set is not used for training. It is evaluated in the original, slot-swapped, mirrored, and mirrored-plus-slot-swapped forms.

### Model architecture

The classifier is a fully connected neural network built with TensorFlow and Keras.

| Layer | Configuration |
|---|---|
| Input | 128 features |
| Dense | 256 units, ReLU |
| Batch Normalisation | Applied |
| Dropout | 0.3 |
| Dense | 128 units, ReLU |
| Batch Normalisation | Applied |
| Dropout | 0.2 |
| Dense | 64 units, ReLU |
| Output | 36 units, Softmax |

The model uses the Adam optimiser, a learning rate of 0.001 and sparse categorical cross-entropy loss. The output layer has one unit for each class.

### Training configuration

| Parameter | Value |
|---|---:|
| Random seed | 42 |
| Batch size | 64 |
| Maximum epochs | 100 |
| Learning rate | 0.001 |
| Validation ratio | 15% |
| Early stopping patience | 12 epochs |
| Learning rate reduction factor | 0.5 |
| Learning rate reduction patience | 5 epochs |
| Minimum learning rate | 0.000001 |

Three callbacks are used:

- **EarlyStopping:** Monitors validation loss and stops training after 12 epochs without improvement. The best validation weights are restored.
- **ReduceLROnPlateau:** Halves the learning rate when validation loss stops improving for five epochs.
- **ModelCheckpoint:** Saves the best model according to validation loss as `models/best_model.keras`.

After training, the model with the restored best validation weights is saved as `models/asl_classifier.keras`.

## Evaluation

The test set is evaluated in four configurations:

| Evaluation | Description |
|---|---|
| Original | Original extracted test features. |
| Hand slots swapped | The two 64-value hand blocks are exchanged. |
| Mirrored | Local X coordinates are reflected and the hand blocks are reordered. |
| Mirrored and hand slots swapped | The mirrored features with the two blocks exchanged. |

The script also calculates a combined accuracy and classification report across all four test variants. This combined result includes four representations of each successfully processed test image; it is not the accuracy on four times as many independent source images.

Generated files:

| File | Contents |
|---|---|
| `results/evaluation.json` | Loss and accuracy for each test variant, combined accuracy, training time, completed epochs and feature configuration. |
| `results/classification_report.json` | Precision, recall, F1-score and support for each class across the combined test variants. |
| `results/training_history.png` | Training and validation accuracy and loss by epoch. |
| `results/confusion_matrix.png` | Confusion matrix across the combined test variants. |

### Training visualisations

The following figures are generated during model training and saved in the `results/` directory.

**Training History**

This figure shows the training and validation accuracy and loss across epochs. It helps illustrate the model's learning progress and convergence.

![Training history](results/training_history.png)

**Confusion Matrix**

This figure shows the classification results across all 36 classes, highlighting correct predictions and misclassifications.

![Confusion matrix](results/confusion_matrix.png)



Actual metrics are produced when the training script is executed; they are not fixed values in the source code.

## Installation

### Requirements

The project uses Python and the following libraries:

- TensorFlow
- MediaPipe
- OpenCV
- NumPy
- Scikit-learn
- Matplotlib
- Seaborn

### Clone the repository

```bash
git clone https://github.com/Fr0xty/asl-hand-sign-recognition.git
cd asl-hand-sign-recognition
```

### Create a virtual environment

**Windows:**

```bash
python -m venv .venv
.venv\Scripts\activate
```

**Linux / macOS:**

```bash
python3 -m venv .venv
source .venv/bin/activate
```

Install dependencies:

```bash
pip install -r requirements.txt
```

## MediaPipe model setup

The project uses Google's MediaPipe Hand Landmarker task model.

Create the `models` directory if it does not already exist, then download the model:

```bash
curl -L \
  "https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task" \
  -o models/hand_landmarker.task
```

The expected path is `models/hand_landmarker.task`.

## Usage

Run the scripts in this order.

### Prepare the dataset

Place the 36 raw class folders inside `data/raw_images/`, then run:

```bash
python prepare_dataset.py
```

The script extracts the one-hand or two-hand features and saves the arrays in `output/`.

### Train the classifier

After preprocessing completes, run:

```bash
python train_classifier.py
```

The script trains the classifier, evaluates the four test variants and saves the model and evaluation outputs.

The webcam application loads:

```text
models/asl_classifier.keras
```

### Start webcam recognition

Run:

```bash
python webcam.py
```

The application opens the default webcam and displays the predicted class and confidence.

| Key | Action |
|---|---|
| `Q` | Exit |
| `Esc` | Exit |
| `C` | Clear prediction history |

## Real-time prediction

For each webcam frame:

1. The camera captures a frame.
2. Frames larger than 640 pixels on their longest side are resized.
3. MediaPipe detects up to two hands.
4. The hands are sorted from left to right in the original, unmirrored frame.
5. Each valid hand is converted into its 64-value feature block.
6. The 128-value feature vector is passed to the classifier.
7. The probabilities from the latest seven frames are averaged to smooth the displayed prediction.

A confidence threshold of `0.60` is used. Predictions below this threshold are displayed as **Uncertain**. If no valid hand is detected, the prediction history is cleared.

The webcam display is mirrored for a more natural viewing experience, but detection and feature extraction use the original camera frame. This keeps the inference preprocessing consistent with the training pipeline.

## Limitations

- **Static signs:** The model classifies static hand configurations. It does not analyse movement over time. Letters such as J and Z are represented by the static images available in the dataset; the model does not recognise their complete movement sequences.
- **Two-hand detection is not guaranteed:** The pipeline can represent up to two hands, but MediaPipe may fail to detect a hand because of occlusion, lighting, camera framing or hand position.
- **Hand-slot augmentation is not a guarantee:** Swapping feature blocks during training encourages the same class prediction regardless of slot order. It does not guarantee identical predictions for every possible image or signing style. The slot-swapped test result should be checked after training.
- **Participant overlap:** The dataset is randomly split at image level within each class. Images from the same volunteer may appear in both training and testing subsets, so the test result does not measure generalisation to completely unseen participants.
- **No temporal modelling:** The classifier does not recognise continuous signing or signs that require movement sequences.
- **Limited vocabulary:** The model covers the 26 alphabet letters and 10 digits. It does not recognise complete words, phrases, facial expressions or the wider ASL vocabulary.
- **Dataset coverage:** Performance depends on the hand configurations and variation represented in the source dataset. Webcam performance should be tested with people and conditions outside the training images.

## Possible improvements

- Add temporal modelling for movement-based signs.
- Create participant-independent training and testing splits.
- Collect additional webcam samples from people not represented in the source dataset.
- Evaluate performance across different camera positions, lighting conditions and signing styles.
- Expand the model to cover more ASL vocabulary.

## Technologies used

| Technology | Purpose |
|---|---|
| Python | Main programming language |
| MediaPipe | Hand detection and landmark extraction |
| TensorFlow / Keras | Neural network training and inference |
| OpenCV | Image processing and webcam access |
| NumPy | Feature and label arrays |
| Scikit-learn | Dataset splitting and evaluation metrics |
| Matplotlib | Training plots |
| Seaborn | Confusion matrix visualisation |
