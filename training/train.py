from pathlib import Path
import json
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers


# ============================================================
# AI FACE DETECTOR - MODEL TRAINING
# ============================================================

print("=" * 60)
print("AI FACE DETECTOR - TRAINING")
print("=" * 60)

# ------------------------------------------------------------
# 1. Project paths
# ------------------------------------------------------------

# training/train.py
# parents[0] = training
# parents[1] = AI-Face-Detector
PROJECT_ROOT = Path(__file__).resolve().parents[1]

DATASET_ROOT = PROJECT_ROOT / "dataset"
MODEL_ROOT = PROJECT_ROOT / "model"

MODEL_ROOT.mkdir(parents=True, exist_ok=True)


# ------------------------------------------------------------
# 2. Find dataset automatically
# ------------------------------------------------------------

possible_dataset_paths = [
    DATASET_ROOT / "real_vs_fake" / "real-vs-fake",

    DATASET_ROOT / "real-vs-fake",

    DATASET_ROOT / "real_vs_fake",
]


def is_valid_dataset(path):
    """Check whether a folder contains train/valid/test datasets."""

    if not path.exists():
        return False

    train_path = path / "train"
    valid_path = path / "valid"
    test_path = path / "test"

    if not train_path.exists():
        return False

    # At minimum train must contain fake and real
    fake_path = train_path / "fake"
    real_path = train_path / "real"

    return fake_path.exists() and real_path.exists()


DATASET_PATH = None

for path in possible_dataset_paths:
    if is_valid_dataset(path):
        DATASET_PATH = path
        break


# ------------------------------------------------------------
# 3. If normal paths don't work, search automatically
# ------------------------------------------------------------

if DATASET_PATH is None:

    print("\nSearching for dataset folders...")

    for train_folder in DATASET_ROOT.rglob("train"):

        fake_folder = train_folder / "fake"
        real_folder = train_folder / "real"

        if fake_folder.exists() and real_folder.exists():

            DATASET_PATH = train_folder.parent

            print("Dataset found:")
            print(DATASET_PATH)

            break


# ------------------------------------------------------------
# 4. Stop if dataset cannot be found
# ------------------------------------------------------------

if DATASET_PATH is None:

    print("\nERROR: Dataset could not be found.")

    print("\nExpected structure:")
    print(
        """
dataset/
└── real_vs_fake/
    └── real-vs-fake/
        ├── train/
        │   ├── fake/
        │   └── real/
        ├── valid/
        │   ├── fake/
        │   └── real/
        └── test/
            ├── fake/
            └── real/
"""
    )

    raise FileNotFoundError(
        "Could not find the real-vs-fake dataset."
    )


print("\nDataset location:")
print(DATASET_PATH)


# ------------------------------------------------------------
# 5. Dataset folders
# ------------------------------------------------------------

TRAIN_DIR = DATASET_PATH / "train"
VALID_DIR = DATASET_PATH / "valid"
TEST_DIR = DATASET_PATH / "test"

print("\nTrain folder:")
print(TRAIN_DIR)

print("\nValidation folder:")
print(VALID_DIR)

print("\nTest folder:")
print(TEST_DIR)


# ------------------------------------------------------------
# 6. Check folders
# ------------------------------------------------------------

if not TRAIN_DIR.exists():
    raise FileNotFoundError(f"Train folder not found: {TRAIN_DIR}")

if not VALID_DIR.exists():
    raise FileNotFoundError(f"Validation folder not found: {VALID_DIR}")

if not TEST_DIR.exists():
    raise FileNotFoundError(f"Test folder not found: {TEST_DIR}")


if not (TRAIN_DIR / "fake").exists():
    raise FileNotFoundError(f"Fake training folder not found: {TRAIN_DIR / 'fake'}")

if not (TRAIN_DIR / "real").exists():
    raise FileNotFoundError(f"Real training folder not found: {TRAIN_DIR / 'real'}")


# ------------------------------------------------------------
# 7. TensorFlow information
# ------------------------------------------------------------

print("\nTensorFlow version:")
print(tf.__version__)


# ------------------------------------------------------------
# 8. Configuration
# ------------------------------------------------------------

IMAGE_SIZE = (128, 128)

BATCH_SIZE = 32

EPOCHS = 5

SEED = 42


# ------------------------------------------------------------
# 9. Load training dataset
# ------------------------------------------------------------

print("\nLoading training dataset...")

train_ds = tf.keras.utils.image_dataset_from_directory(
    TRAIN_DIR,
    labels="inferred",
    label_mode="binary",
    image_size=IMAGE_SIZE,
    batch_size=BATCH_SIZE,
    shuffle=True,
    seed=SEED
)


# ------------------------------------------------------------
# 10. Load validation dataset
# ------------------------------------------------------------

print("\nLoading validation dataset...")

valid_ds = tf.keras.utils.image_dataset_from_directory(
    VALID_DIR,
    labels="inferred",
    label_mode="binary",
    image_size=IMAGE_SIZE,
    batch_size=BATCH_SIZE,
    shuffle=False
)


# ------------------------------------------------------------
# 11. Load test dataset
# ------------------------------------------------------------

print("\nLoading test dataset...")

test_ds = tf.keras.utils.image_dataset_from_directory(
    TEST_DIR,
    labels="inferred",
    label_mode="binary",
    image_size=IMAGE_SIZE,
    batch_size=BATCH_SIZE,
    shuffle=False
)


# ------------------------------------------------------------
# 12. Display class names
# ------------------------------------------------------------

class_names = train_ds.class_names

print("\nClasses detected:")
print(class_names)


# ------------------------------------------------------------
# 13. Save class names
# ------------------------------------------------------------

classes_file = MODEL_ROOT / "classes.json"

with open(classes_file, "w") as f:
    json.dump(class_names, f)

print("\nClasses saved to:")
print(classes_file)


# ------------------------------------------------------------
# 14. Improve dataset performance
# ------------------------------------------------------------

AUTOTUNE = tf.data.AUTOTUNE

train_ds = train_ds.prefetch(buffer_size=AUTOTUNE)
valid_ds = valid_ds.prefetch(buffer_size=AUTOTUNE)
test_ds = test_ds.prefetch(buffer_size=AUTOTUNE)


# ------------------------------------------------------------
# 15. Data augmentation
# ------------------------------------------------------------

data_augmentation = keras.Sequential(
    [
        layers.RandomFlip("horizontal"),
        layers.RandomRotation(0.05),
        layers.RandomZoom(0.10),
    ],
    name="data_augmentation"
)


# ------------------------------------------------------------
# 16. Build CNN model
# ------------------------------------------------------------

print("\nBuilding CNN model...")

model = keras.Sequential(
    [

        # Input
        layers.Input(shape=(128, 128, 3)),

        # Data augmentation
        data_augmentation,

        # Normalize pixels
        layers.Rescaling(1.0 / 255),

        # CNN Block 1
        layers.Conv2D(
            32,
            (3, 3),
            activation="relu",
            padding="same"
        ),

        layers.MaxPooling2D(),

        # CNN Block 2
        layers.Conv2D(
            64,
            (3, 3),
            activation="relu",
            padding="same"
        ),

        layers.MaxPooling2D(),

        # CNN Block 3
        layers.Conv2D(
            128,
            (3, 3),
            activation="relu",
            padding="same"
        ),

        layers.MaxPooling2D(),

        # Dropout
        layers.Dropout(0.3),

        # Flatten
        layers.Flatten(),

        # Dense
        layers.Dense(128, activation="relu"),

        layers.Dropout(0.4),

        # Binary output
        layers.Dense(1, activation="sigmoid")
    ]
)


# ------------------------------------------------------------
# 17. Compile model
# ------------------------------------------------------------

model.compile(
    optimizer=keras.optimizers.Adam(
        learning_rate=0.0001
    ),

    loss="binary_crossentropy",

    metrics=[
        "accuracy"
    ]
)


# ------------------------------------------------------------
# 18. Show model
# ------------------------------------------------------------

print("\nModel architecture:")
model.summary()


# ------------------------------------------------------------
# 19. Save best model during training
# ------------------------------------------------------------

best_model_path = MODEL_ROOT / "face_detector.keras"

checkpoint = keras.callbacks.ModelCheckpoint(
    filepath=best_model_path,
    monitor="val_accuracy",
    save_best_only=True,
    mode="max",
    verbose=1
)


# ------------------------------------------------------------
# 20. Early stopping
# ------------------------------------------------------------

early_stopping = keras.callbacks.EarlyStopping(
    monitor="val_loss",
    patience=2,
    restore_best_weights=True,
    verbose=1
)


# ------------------------------------------------------------
# 21. Train model
# ------------------------------------------------------------

print("\n")
print("=" * 60)
print("STARTING TRAINING")
print("=" * 60)

history = model.fit(
    train_ds,
    validation_data=valid_ds,
    epochs=EPOCHS,
    callbacks=[
        checkpoint,
        early_stopping
    ]
)


# ------------------------------------------------------------
# 22. Evaluate test dataset
# ------------------------------------------------------------

print("\n")
print("=" * 60)
print("TESTING MODEL")
print("=" * 60)

test_loss, test_accuracy = model.evaluate(
    test_ds,
    verbose=1
)


print("\nTest Loss:")
print(test_loss)

print("\nTest Accuracy:")
print(f"{test_accuracy * 100:.2f}%")


# ------------------------------------------------------------
# 23. Save final model
# ------------------------------------------------------------

final_model_path = MODEL_ROOT / "face_detector_final.keras"

model.save(final_model_path)


# ------------------------------------------------------------
# 24. Training completed
# ------------------------------------------------------------

print("\n")
print("=" * 60)
print("TRAINING COMPLETED")
print("=" * 60)

print("\nBest model:")
print(best_model_path)

print("\nFinal model:")
print(final_model_path)

print("\nClasses:")
print(class_names)

print("\nTest accuracy:")
print(f"{test_accuracy * 100:.2f}%")

print("\nYour AI face detector model is ready!")

# ============================================================
# QUICK PREDICTION TEST
# ============================================================

import numpy as np
from pathlib import Path
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing import image

print("\n" + "=" * 60)
print("QUICK MODEL TEST")
print("=" * 60)

# Load the trained model
test_model = load_model(MODEL_ROOT / "face_detector_final.keras")

# Dataset test folders
test_fake = DATASET_PATH / "test" / "fake"
test_real = DATASET_PATH / "test" / "real"


def test_image(img_path):
    img = image.load_img(
        img_path,
        target_size=(IMAGE_HEIGHT, IMAGE_WIDTH)
    )

    img_array = image.img_to_array(img)
    img_array = img_array / 255.0
    img_array = np.expand_dims(img_array, axis=0)

    prediction = float(
        test_model.predict(img_array, verbose=0)[0][0]
    )

    if prediction >= 0.5:
        predicted = "real"
        confidence = prediction * 100
    else:
        predicted = "fake"
        confidence = (1 - prediction) * 100

    return predicted, confidence


print("\nFAKE IMAGES")
print("-" * 60)

fake_images = list(test_fake.glob("*"))[:10]

for img_path in fake_images:

    try:
        predicted, confidence = test_image(img_path)

        correct = predicted == "fake"

        print(
            f"{img_path.name[:20]:20} "
            f"→ {predicted.upper():5} "
            f"{confidence:6.2f}% "
            f"{'✓' if correct else '✗'}"
        )

    except Exception as e:
        print("Error:", img_path.name, e)


print("\nREAL IMAGES")
print("-" * 60)

real_images = list(test_real.glob("*"))[:10]

for img_path in real_images:

    try:
        predicted, confidence = test_image(img_path)

        correct = predicted == "real"

        print(
            f"{img_path.name[:20]:20} "
            f"→ {predicted.upper():5} "
            f"{confidence:6.2f}% "
            f"{'✓' if correct else '✗'}"
        )

    except Exception as e:
        print("Error:", img_path.name, e)

print("\n" + "=" * 60)
print("QUICK TEST COMPLETE")
print("=" * 60)