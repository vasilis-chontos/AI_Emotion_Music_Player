# ==================================================
# PART 3 - FLASK WEB APPLICATION
# ==================================================

import os
os.environ["TF_USE_LEGACY_KERAS"] = "1"

import cv2
import numpy as np
import base64
import json

from io import BytesIO
from pathlib import Path
from collections import Counter
from PIL import Image, ImageOps

from flask import Flask, render_template, request
from deepface import DeepFace
from ultralytics import YOLO
from groq import Groq, APITimeoutError
from dotenv import load_dotenv


# Application configuration

BASE_DIR = Path(__file__).resolve().parent

load_dotenv(BASE_DIR / ".env")

app = Flask(__name__)

app.config["MAX_CONTENT_LENGTH"] = 16 * 1024 * 1024

client = Groq(
    api_key=os.getenv("GROQ_API_KEY"),
    timeout=30.0,
    max_retries=0
)

LLM_MODEL = "openai/gpt-oss-20b"

object_model = YOLO(
    str(BASE_DIR / "yolo11n.pt")
)


# ==================================================
# OBJECT DETECTION
# ==================================================

def detect_objects(image):

    result = object_model.predict(
        source=image,
        conf=0.25,
        device="cpu",
        verbose=False
    )[0]

    objects = []

    for class_id in result.boxes.cls.tolist():

        objects.append(
            result.names[int(class_id)]
        )

    return dict(Counter(objects))


# ==================================================
# FACIAL EXPRESSION RECOGNITION
# ==================================================

def recognize_emotions(image):

    try:

        results = DeepFace.analyze(
            img_path=image,
            actions=["emotion"],
            detector_backend="retinaface",
            enforce_detection=True
        )

        return results

    except ValueError as error:

        if "face could not be detected" in str(error).lower():
            return []

        raise


# ==================================================
# LLM RESPONSE GENERATION
# ==================================================

def generate_response(objects, emotions):

    prompt = (
        f"Detected objects and counts: {objects}. "
        f"Predicted facial expressions: {emotions}. "
        "Write a short descriptive paragraph in 2-3 sentences. "
        "Use only the provided information. "
        "Do not invent objects, actions or emotions. "
        "Treat facial expressions as model predictions. "
        "Recommend one music genre based on the predicted "
        "facial expressions and briefly explain why. "
        "If no facial expression is detected, provide "
        "a general music suggestion. "
        "Return a JSON object with two string fields: "
        "'description' and 'recommendation'."
    )

    response = client.chat.completions.create(

        model=LLM_MODEL,

        messages=[
            {
                "role": "user",
                "content": prompt
            }
        ],

        response_format={"type": "json_object"},

        temperature=0.2,

        max_completion_tokens=1024
    )

    content = response.choices[0].message.content

    if not content or not content.strip():

        raise ValueError("Empty LLM response.")

    data = json.loads(content)

    description = data.get("description", "")
    recommendation = data.get("recommendation", "")

    if not isinstance(description, str) or not description.strip():

        raise ValueError("Image description is unavailable.")

    if not isinstance(recommendation, str):

        recommendation = ""

    return description.strip(), recommendation.strip()


# ==================================================
# IMAGE ANNOTATION
# ==================================================

def annotate_image(image, results):

    annotated = image.copy()

    scale = max(0.6, image.shape[1] / 1500)

    thickness = max(2, int(scale * 2))

    for face in results:

        emotion = face["dominant_emotion"]
        confidence = face["emotion"][emotion]

        region = face["region"]

        x = region["x"]
        y = region["y"]
        w = region["w"]
        h = region["h"]

        cv2.rectangle(
            annotated,
            (x, y),
            (x + w, y + h),
            (0, 255, 0),
            thickness
        )

        cv2.putText(
            annotated,
            f"{emotion}: {confidence:.1f}%",
            (x, max(25, y - 10)),
            cv2.FONT_HERSHEY_SIMPLEX,
            scale,
            (0, 255, 0),
            thickness
        )

    return annotated


# ==================================================
# FLASK ROUTES
# ==================================================

@app.route("/", methods=["GET", "POST"])
def index():

    objects = {}
    emotions = []
    description = ""
    recommendation = ""
    error = ""
    filename = ""
    image_data = ""

    if request.method == "POST":

        file = request.files.get("image")

        if not file or not file.filename:

            error = "Please select an image."

        else:

            filename = file.filename

            try:

                uploaded_image = Image.open(
                    BytesIO(file.read())
                )

                if uploaded_image.format not in {
                    "JPEG", "PNG", "WEBP"
                }:
                    raise ValueError("Unsupported image format.")

                if uploaded_image.width * uploaded_image.height > 40000000:
                    raise ValueError("Image resolution is too large.")

                uploaded_image = ImageOps.exif_transpose(
                    uploaded_image
                )

                uploaded_image.thumbnail((1600, 1600))

                image = cv2.cvtColor(
                    np.array(uploaded_image.convert("RGB")),
                    cv2.COLOR_RGB2BGR
                )

            except Exception:

                return render_template(
                    "index.html",
                    filename=filename,
                    error="Invalid or unsupported image file."
                )

            try:

                objects = detect_objects(image)

                faces = recognize_emotions(image)

                emotions = [
                    face["dominant_emotion"]
                    for face in faces
                ]

                annotated = annotate_image(image, faces)

                success, encoded = cv2.imencode(
                    ".jpg", annotated
                )

                if success:

                    image_data = (
                        "data:image/jpeg;base64," +
                        base64.b64encode(
                            encoded.tobytes()
                        ).decode("utf-8")
                    )

                description, recommendation = generate_response(
                    objects, emotions
                )

            except APITimeoutError:

                error = (
                    "The AI service is taking too long. "
                    "Please try again."
                )

                description = "AI description is temporarily unavailable."

            except Exception as e:

                print("Processing error:", e)

                error = (
                    "Unable to complete the analysis. "
                    "Please try again."
                )

                if image_data:

                    description = "AI description is unavailable."

    return render_template(

        "index.html",

        filename=filename,
        image_data=image_data,
        objects=objects,
        emotions=emotions,
        description=description,
        recommendation=recommendation,
        error=error

    )


# ==================================================
# ERROR HANDLING
# ==================================================

@app.errorhandler(413)
def image_too_large(error):

    return render_template(
        "index.html",
        error="Image is too large. Maximum file size is 16 MB."
    ), 413


# ==================================================
# RUN APPLICATION
# ==================================================

if __name__ == "__main__":

    app.run(debug=False)