from pathlib import Path
import json

import numpy as np
from PIL import Image
from flask import Flask, render_template, request
from werkzeug.utils import secure_filename
from tensorflow.keras.models import load_model


# ============================================================
# 1. PROJECT PATHS
# ============================================================

APP_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = APP_DIR.parent

MODEL_DIR = PROJECT_ROOT / "model"
UPLOAD_DIR = APP_DIR / "static" / "uploads"

MODEL_PATH = MODEL_DIR / "face_detector_final.keras"
CLASSES_PATH = MODEL_DIR / "classes.json"

UPLOAD_DIR.mkdir(parents=True, exist_ok=True)


# ============================================================
# 2. FLASK APP
# ============================================================

app = Flask(__name__)

app.config["UPLOAD_FOLDER"] = str(UPLOAD_DIR)
app.config["MAX_CONTENT_LENGTH"] = 10 * 1024 * 1024  # 10 MB


# ============================================================
# 3. LOAD MODEL
# ============================================================

print("Loading AI face detector...")

if not MODEL_PATH.exists():
    raise FileNotFoundError(
        f"Model not found:\n{MODEL_PATH}"
    )

model = load_model(MODEL_PATH)

print("AI model loaded successfully!")
print("Model input shape:", model.input_shape)


# ============================================================
# 4. LOAD CLASS NAMES
# ============================================================

# Default classes from your training
class_names = ["fake", "real"]

if CLASSES_PATH.exists():
    try:
        with open(CLASSES_PATH, "r", encoding="utf-8") as file:
            data = json.load(file)

        # Handle different possible JSON formats
        if isinstance(data, list):
            class_names = data

        elif isinstance(data, dict):
            if "classes" in data:
                class_names = data["classes"]

            elif "class_names" in data:
                class_names = data["class_names"]

        print("Classes:", class_names)

    except Exception as error:
        print("Could not read classes.json:", error)
        print("Using default classes:", class_names)

else:
    print("classes.json not found.")
    print("Using default classes:", class_names)


# ============================================================
# 5. GET IMAGE SIZE FROM MODEL
# ============================================================

try:
    input_shape = model.input_shape

    # Typical CNN input:
    # (None, height, width, channels)

    IMAGE_HEIGHT = int(input_shape[1])
    IMAGE_WIDTH = int(input_shape[2])

except Exception:
    # Fallback
    IMAGE_HEIGHT = 224
    IMAGE_WIDTH = 224


print(
    f"Image size required by model: "
    f"{IMAGE_WIDTH} x {IMAGE_HEIGHT}"
)


# ============================================================
# 6. PREPROCESS IMAGE
# ============================================================

def preprocess_image(image_path):
    """
    Prepare an uploaded image for the AI model.
    """

    image = Image.open(image_path).convert("RGB")

    image = image.resize(
        (IMAGE_WIDTH, IMAGE_HEIGHT)
    )

    image_array = np.array(image, dtype=np.float32)

    # Add batch dimension
    # (height, width, 3)
    # becomes
    # (1, height, width, 3)

    image_array = np.expand_dims(
        image_array,
        axis=0
    )

    return image_array


# ============================================================
# 7. PREDICTION
# ============================================================

def predict_image(image_path):

    processed_image = preprocess_image(image_path)

    prediction = model.predict(
        processed_image,
        verbose=0
    )

    prediction = np.asarray(prediction)

    print("Raw prediction:", prediction)

    # --------------------------------------------------------
    # Case 1:
    # Model outputs one value
    # Example:
    # [[0.82]]
    # --------------------------------------------------------

    if prediction.shape[-1] == 1:

        probability = float(prediction[0][0])

        if probability >= 0.5:
            predicted_index = 1
            confidence = probability
        else:
            predicted_index = 0
            confidence = 1 - probability

    # --------------------------------------------------------
    # Case 2:
    # Model outputs two probabilities
    # Example:
    # [[0.2, 0.8]]
    # --------------------------------------------------------

    else:

        probabilities = prediction[0]

        predicted_index = int(
            np.argmax(probabilities)
        )

        confidence = float(
            probabilities[predicted_index]
        )

    # Make sure index is valid
    if predicted_index >= len(class_names):
        predicted_index = 0

    predicted_class = class_names[predicted_index]

    confidence_percentage = round(
        confidence * 100,
        2
    )

    return predicted_class, confidence_percentage


# ============================================================
# 8. HOME PAGE
# ============================================================

@app.route("/", methods=["GET", "POST"])
def home():

    result = None
    confidence = None
    image_url = None
    error = None

    if request.method == "POST":

        # Check whether image was submitted
        if "image" not in request.files:

            error = "Please select an image."

            return render_template(
                "index.html",
                result=result,
                confidence=confidence,
                image_url=image_url,
                error=error
            )

        file = request.files["image"]

        # Check filename
        if file.filename == "":

            error = "Please select an image."

            return render_template(
                "index.html",
                result=result,
                confidence=confidence,
                image_url=image_url,
                error=error
            )

        # Allowed image formats
        allowed_extensions = {
            ".jpg",
            ".jpeg",
            ".png",
            ".webp"
        }

        extension = Path(
            file.filename
        ).suffix.lower()

        if extension not in allowed_extensions:

            error = (
                "Invalid file type. "
                "Please upload JPG, JPEG, PNG or WEBP."
            )

            return render_template(
                "index.html",
                result=result,
                confidence=confidence,
                image_url=image_url,
                error=error
            )

        # Secure filename
        filename = secure_filename(
            file.filename
        )

        # Save uploaded image
        save_path = UPLOAD_DIR / filename

        file.save(save_path)

        try:

            # AI prediction
            result, confidence = predict_image(
                save_path
            )

            # URL used by HTML
            image_url = (
                "/static/uploads/"
                + filename
            )

        except Exception as error_message:

            print(
                "Prediction error:",
                error_message
            )

            error = (
                "Could not analyze the image. "
                "Check the terminal for details."
            )

    return render_template(
        "index.html",
        result=result,
        confidence=confidence,
        image_url=image_url,
        error=error
    )


# ============================================================
# 9. RUN APPLICATION
# ============================================================

if __name__ == "__main__":

    print()
    print("=" * 55)
    print("AI FACE DETECTOR")
    print("=" * 55)
    print("Open your browser at:")
    print("http://127.0.0.1:5000")
    print("=" * 55)
    print()

    app.run(
        debug=True,
        host="127.0.0.1",
        port=5000
    )