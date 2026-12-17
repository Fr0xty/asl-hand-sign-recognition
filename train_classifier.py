import json
import time
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
import tensorflow as tf

from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.model_selection import train_test_split


# Configuration
DATA_DIR = Path("output")
MODEL_DIR = Path("models")
RESULT_DIR = Path("results")

RANDOM_SEED = 42
BATCH_SIZE = 64
EPOCHS = 100
LEARNING_RATE = 0.001
VALIDATION_RATIO = 0.15

LANDMARK_COUNT = 21
VALUES_PER_LANDMARK = 3
HAND_FEATURE_SIZE = LANDMARK_COUNT * VALUES_PER_LANDMARK + 1
MAX_HANDS = 2
FEATURE_SIZE = HAND_FEATURE_SIZE * MAX_HANDS


def load_dataset():
    """Load prepared feature arrays and verify their dimensions."""

    X_train = np.load(DATA_DIR / "train_features.npy")
    y_train = np.load(DATA_DIR / "train_labels.npy")
    X_test = np.load(DATA_DIR / "test_features.npy")
    y_test = np.load(DATA_DIR / "test_labels.npy")
    classes = np.load(DATA_DIR / "classes.npy")

    if X_train.ndim != 2 or X_train.shape[1] != FEATURE_SIZE:
        raise ValueError(
            f"Expected training features with shape (samples, {FEATURE_SIZE}), "
            f"received {X_train.shape}."
        )

    if X_test.ndim != 2 or X_test.shape[1] != FEATURE_SIZE:
        raise ValueError(
            f"Expected testing features with shape (samples, {FEATURE_SIZE}), "
            f"received {X_test.shape}."
        )

    if len(classes) != 36:
        raise ValueError(f"Expected 36 classes, received {len(classes)}.")

    if len(X_train) != len(y_train) or len(X_test) != len(y_test):
        raise ValueError("Feature and label array lengths do not match.")

    if len(X_train) == 0 or len(X_test) == 0:
        raise ValueError("Training or testing dataset is empty.")

    return X_train, y_train, X_test, y_test, classes


def swap_hand_slots(features):
    """Swap the two 64-value hand blocks without changing their contents."""

    blocks = features.reshape(-1, MAX_HANDS, HAND_FEATURE_SIZE)
    return blocks[:, ::-1, :].reshape(-1, FEATURE_SIZE).copy()


def mirror_features(features):
    """
    Reflect each hand's local X coordinates and reverse the hand blocks.

    Reversing the blocks preserves left-to-right slot ordering after
    horizontal reflection of the original image.
    """

    mirrored = features.copy()

    for hand_index in range(MAX_HANDS):
        start = hand_index * HAND_FEATURE_SIZE
        end = start + LANDMARK_COUNT * VALUES_PER_LANDMARK

        landmarks = mirrored[:, start:end].reshape(
            -1, LANDMARK_COUNT, VALUES_PER_LANDMARK
        )
        landmarks[:, :, 0] *= -1.0

    mirrored = swap_hand_slots(mirrored)
    return mirrored


def augment_dataset(features, labels):
    """
    Generate original, slot-swapped, mirrored and mirrored-plus-swapped
    variants. All variants retain the original class label.
    """

    swapped = swap_hand_slots(features)
    mirrored = mirror_features(features)
    mirrored_swapped = swap_hand_slots(mirrored)

    augmented_features = np.concatenate(
        [features, swapped, mirrored, mirrored_swapped],
        axis=0
    )

    augmented_labels = np.tile(labels, 4)

    return augmented_features, augmented_labels


def build_model(input_size, num_classes):
    """Build the fully connected classifier for all 36 classes."""

    model = tf.keras.Sequential([
        tf.keras.layers.Input(shape=(input_size,)),

        tf.keras.layers.Dense(256, activation="relu"),
        tf.keras.layers.BatchNormalization(),
        tf.keras.layers.Dropout(0.3),

        tf.keras.layers.Dense(128, activation="relu"),
        tf.keras.layers.BatchNormalization(),
        tf.keras.layers.Dropout(0.2),

        tf.keras.layers.Dense(64, activation="relu"),

        tf.keras.layers.Dense(num_classes, activation="softmax")
    ])

    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=LEARNING_RATE),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"]
    )

    return model


def plot_training_history(history):
    """Save training and validation accuracy/loss curves."""

    fig, axes = plt.subplots(1, 2, figsize=(12, 5))

    axes[0].plot(history.history["accuracy"], label="Training")
    axes[0].plot(history.history["val_accuracy"], label="Validation")
    axes[0].set_title("Model Accuracy")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Accuracy")
    axes[0].legend()
    axes[0].grid(True)

    axes[1].plot(history.history["loss"], label="Training")
    axes[1].plot(history.history["val_loss"], label="Validation")
    axes[1].set_title("Model Loss")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Loss")
    axes[1].legend()
    axes[1].grid(True)

    plt.tight_layout()
    plt.savefig(RESULT_DIR / "training_history.png", dpi=200)
    plt.close(fig)


def plot_confusion_matrix(y_true, y_pred, classes):
    """Save the confusion matrix for the combined test variants."""

    cm = confusion_matrix(
        y_true,
        y_pred,
        labels=np.arange(len(classes))
    )

    fig, ax = plt.subplots(figsize=(15, 13))

    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=classes,
        yticklabels=classes,
        ax=ax
    )

    ax.set_title("Confusion Matrix (All Test Variants)")
    ax.set_xlabel("Predicted Label")
    ax.set_ylabel("Actual Label")

    plt.tight_layout()
    plt.savefig(RESULT_DIR / "confusion_matrix.png", dpi=200)
    plt.close(fig)


def evaluate_variant(model, features, labels):
    """Return loss, accuracy and class predictions for one test variant."""

    loss, accuracy = model.evaluate(features, labels, verbose=0)
    probabilities = model.predict(features, batch_size=BATCH_SIZE, verbose=0)
    predictions = np.argmax(probabilities, axis=1)

    return float(loss), float(accuracy), predictions


def main():
    np.random.seed(RANDOM_SEED)
    tf.random.set_seed(RANDOM_SEED)

    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    RESULT_DIR.mkdir(parents=True, exist_ok=True)

    print("=" * 64)
    print("ASL TWO-HAND CLASSIFIER TRAINING")
    print("=" * 64)

    X_train, y_train, X_test, y_test, classes = load_dataset()

    print(f"Original training samples: {X_train.shape}")
    print(f"Original testing samples:  {X_test.shape}")
    print(f"Number of classes: {len(classes)}")
    print(f"Input features per sample: {FEATURE_SIZE}")

    # Split before augmentation so transformed copies of a sample
    # cannot appear in both training and validation subsets.
    X_train, X_val, y_train, y_val = train_test_split(
        X_train,
        y_train,
        test_size=VALIDATION_RATIO,
        random_state=RANDOM_SEED,
        stratify=y_train
    )

    print("\nOriginal data split:")
    print(f"  Training:   {len(X_train)}")
    print(f"  Validation: {len(X_val)}")
    print(f"  Testing:    {len(X_test)}")

    X_train_aug, y_train_aug = augment_dataset(X_train, y_train)
    X_val_aug, y_val_aug = augment_dataset(X_val, y_val)

    print("\nAfter four-way augmentation:")
    print(f"  Training:   {X_train_aug.shape}")
    print(f"  Validation: {X_val_aug.shape}")
    print(f"  Testing:    {X_test.shape}")

    model = build_model(FEATURE_SIZE, len(classes))
    model.summary()

    callbacks = [
        tf.keras.callbacks.EarlyStopping(
            monitor="val_loss",
            patience=12,
            restore_best_weights=True
        ),
        tf.keras.callbacks.ReduceLROnPlateau(
            monitor="val_loss",
            factor=0.5,
            patience=5,
            min_lr=1e-6
        ),
        tf.keras.callbacks.ModelCheckpoint(
            filepath=str(MODEL_DIR / "best_model.keras"),
            monitor="val_loss",
            save_best_only=True
        )
    ]

    print("\nStarting training...")
    start_time = time.time()

    history = model.fit(
        X_train_aug,
        y_train_aug,
        validation_data=(X_val_aug, y_val_aug),
        epochs=EPOCHS,
        batch_size=BATCH_SIZE,
        callbacks=callbacks,
        verbose=1
    )

    training_time = time.time() - start_time
    print(f"\nTraining completed in {training_time:.2f} seconds.")

    # EarlyStopping restores the best validation weights before this save.
    model.save(MODEL_DIR / "asl_classifier.keras")

    print("\nEvaluating test variants...")

    X_test_swapped = swap_hand_slots(X_test)
    X_test_mirrored = mirror_features(X_test)
    X_test_mirrored_swapped = swap_hand_slots(X_test_mirrored)

    variants = {
        "original": X_test,
        "hand_slots_swapped": X_test_swapped,
        "mirrored": X_test_mirrored,
        "mirrored_and_hand_slots_swapped": X_test_mirrored_swapped
    }

    variant_results = {}
    all_features = []
    all_labels = []
    all_predictions = []

    for name, variant_features in variants.items():
        loss, accuracy, predictions = evaluate_variant(
            model,
            variant_features,
            y_test
        )

        variant_results[name] = {
            "loss": loss,
            "accuracy": accuracy
        }

        all_features.append(variant_features)
        all_labels.append(y_test)
        all_predictions.append(predictions)

        print(f"{name.replace('_', ' ').title()} accuracy: {accuracy * 100:.2f}%")

    y_test_combined = np.concatenate(all_labels)
    predictions_combined = np.concatenate(all_predictions)

    combined_accuracy = accuracy_score(
        y_test_combined,
        predictions_combined
    )

    report = classification_report(
        y_test_combined,
        predictions_combined,
        labels=np.arange(len(classes)),
        target_names=classes.tolist(),
        output_dict=True,
        zero_division=0
    )

    print("\n" + "=" * 64)
    print("TEST RESULTS")
    print("=" * 64)

    for name, result in variant_results.items():
        print(
            f"{name.replace('_', ' ').title()}: "
            f"{result['accuracy'] * 100:.2f}% "
            f"(loss: {result['loss']:.4f})"
        )

    print(f"Combined accuracy across all variants: {combined_accuracy * 100:.2f}%")
    print(f"Training time: {training_time:.2f} seconds")

    print("\nCombined classification report:")
    print(
        classification_report(
            y_test_combined,
            predictions_combined,
            labels=np.arange(len(classes)),
            target_names=classes.tolist(),
            zero_division=0
        )
    )

    results = {
        "test_variants": variant_results,
        "combined_test_accuracy": float(combined_accuracy),
        "training_time_seconds": float(training_time),
        "epochs_completed": len(history.history["loss"]),
        "classes": classes.tolist(),
        "feature_size": FEATURE_SIZE,
        "hand_feature_size": HAND_FEATURE_SIZE,
        "hand_slots": MAX_HANDS,
        "augmentation": [
            "hand_slot_swap",
            "horizontal_landmark_reflection_with_slot_reordering"
        ]
    }

    with open(RESULT_DIR / "evaluation.json", "w", encoding="utf-8") as file:
        json.dump(results, file, indent=4)

    with open(RESULT_DIR / "classification_report.json", "w", encoding="utf-8") as file:
        json.dump(report, file, indent=4)

    plot_training_history(history)
    plot_confusion_matrix(y_test_combined, predictions_combined, classes)

    print("\nSaved outputs:")
    print(f"  Model:      {MODEL_DIR / 'asl_classifier.keras'}")
    print(f"  Best model: {MODEL_DIR / 'best_model.keras'}")
    print(f"  Results:    {RESULT_DIR.resolve()}")


if __name__ == "__main__":
    main()
