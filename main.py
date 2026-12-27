# ==================================================
# PART 1.1 - MODEL SELECTION
# ==================================================

import os
os.environ["TF_USE_LEGACY_KERAS"] = "1"

import time
import platform
import psutil
import cv2
import csv
import tensorflow as tf
from deepface import DeepFace

DETECTOR = "retinaface"
IMAGE_FOLDER = "test_images"
RESULTS_FOLDER = "results"

os.makedirs(RESULTS_FOLDER, exist_ok=True)

EMOTIONS = [
    "happy", "sad", "angry", "fear",
    "disgust", "surprise", "neutral"
]

print("\n--- SYSTEM INFORMATION ---")

print("CPU:", platform.processor())
print("Physical cores:", psutil.cpu_count(logical=False))
print("Logical cores:", psutil.cpu_count())
print("Total RAM (GiB):",
      round(psutil.virtual_memory().total / 1024**3, 2))
print("Available GPUs:", tf.config.list_physical_devices("GPU"))


# ==================================================
# PART 1.2 - MODEL IMPLEMENTATION
# ==================================================

def analyze_image(image_path):

    results = DeepFace.analyze(
        img_path=image_path,
        actions=["emotion"],
        detector_backend=DETECTOR,
        enforce_detection=True
    )

    return results


def annotate_image(image, results):

    scale = max(0.7, image.shape[1] / 1500)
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
            image,
            (x, y),
            (x + w, y + h),
            (0, 255, 0),
            thickness
        )

        label = f"{emotion}: {confidence:.2f}%"

        cv2.putText(
            image,
            label,
            (x, max(30, y - 10)),
            cv2.FONT_HERSHEY_SIMPLEX,
            scale,
            (0, 255, 0),
            thickness
        )

    return image


# ==================================================
# PART 1.3 - MODEL EVALUATION
# ==================================================

reference_labels = {

    "image1.jpg": ["happy", "happy"],
    "image2.jpg": ["neutral"],
    "image3.jpg": ["sad"],
    "image4.jpg": ["neutral", "angry"],
    "image5.jpg": ["surprise"],
    "image6.jpg": ["fear"],
    "image7.jpg": ["disgust"]
}

records = []
inference_times = []

total_expected = 0
total_detected = 0
correct_predictions = 0
evaluated_faces = 0
matching_face_counts = 0
processed_images = 0

process = psutil.Process(os.getpid())

# Warm-up before performance measurement

print("\nLoading pre-trained models...")

analyze_image(
    os.path.join(IMAGE_FOLDER, "image1.jpg")
)

# Evaluate all test images

for filename, expected in reference_labels.items():

    image_path = os.path.join(IMAGE_FOLDER, filename)
    image = cv2.imread(image_path)

    total_expected += len(expected)

    print("\n" + "=" * 50)
    print("IMAGE:", filename)
    print("Reference labels:", expected)

    if image is None:
        print("Error: Invalid image file.")

        records.append({
            "Image": filename,
            "Expected_Faces": len(expected),
            "Status": "Invalid image"
        })

        continue

    start = time.perf_counter()

    try:

        results = analyze_image(image_path)

        results = sorted(
            results,
            key=lambda face: (
                face["region"]["x"] +
                face["region"]["w"] / 2
            )
        )

        status = "Success"

    except ValueError as error:

        if "face could not be detected" in str(error).lower():

            results = []
            status = "No face detected"

        else:

            print("Error:", error)

            records.append({
                "Image": filename,
                "Expected_Faces": len(expected),
                "Status": str(error)
            })

            continue

    except Exception as error:

        print("Error:", error)

        records.append({
            "Image": filename,
            "Expected_Faces": len(expected),
            "Status": str(error)
        })

        continue

    elapsed = time.perf_counter() - start
    ram = process.memory_info().rss / 1024**2

    inference_times.append(elapsed)

    processed_images += 1
    total_detected += len(results)

    count_matches = len(results) == len(expected)

    if count_matches:
        matching_face_counts += 1

    print("Expected faces:", len(expected))
    print("Detected faces:", len(results))
    print(f"Inference time: {elapsed:.3f} seconds")
    print(f"RAM usage: {ram:.2f} MiB")

    for i, face in enumerate(results):

        predicted = face["dominant_emotion"]
        confidence = face["emotion"][predicted]
        region = face["region"]

        actual = expected[i] if count_matches else "Unmatched"

        correct = ""

        if count_matches:

            evaluated_faces += 1
            correct = predicted == actual

            if correct:
                correct_predictions += 1

        print(f"\nFace {i + 1}")
        print("Reference:", actual)
        print("Prediction:", predicted)
        print(f"Confidence: {confidence:.2f}%")
        print("Correct:", correct)
        print("Bounding box:", region)

        record = {
            "Image": filename,
            "Face": i + 1,
            "Expected_Faces": len(expected),
            "Detected_Faces": len(results),
            "Reference": actual,
            "Prediction": predicted,
            "Confidence": round(confidence, 2),
            "Correct": correct,
            "Inference_Time_s": round(elapsed, 3),
            "RAM_MiB": round(ram, 2),
            "X": region["x"],
            "Y": region["y"],
            "Width": region["w"],
            "Height": region["h"],
            "Status": status
        }

        for emotion in EMOTIONS:

            record[emotion] = round(
                face["emotion"][emotion], 2
            )

        records.append(record)

    if not results:

        print("No face detected.")

        records.append({
            "Image": filename,
            "Expected_Faces": len(expected),
            "Detected_Faces": 0,
            "Inference_Time_s": round(elapsed, 3),
            "RAM_MiB": round(ram, 2),
            "Status": status
        })

    annotated = annotate_image(image.copy(), results)

    if not results:

        cv2.putText(
            annotated,
            "No face detected",
            (20, 50),
            cv2.FONT_HERSHEY_SIMPLEX,
            max(1, image.shape[1] / 1500),
            (0, 0, 255),
            3
        )

    output_path = os.path.join(
        RESULTS_FOLDER,
        filename.replace(".jpg", "_annotated.jpg")
    )

    if not cv2.imwrite(output_path, annotated):
        print("Error saving:", output_path)


# Save evaluation results

columns = [
    "Image",
    "Face",
    "Expected_Faces",
    "Detected_Faces",
    "Reference",
    "Prediction",
    "Confidence",
    "Correct",
    "Inference_Time_s",
    "RAM_MiB",
    "X",
    "Y",
    "Width",
    "Height",
    "Status"
] + EMOTIONS

with open(
    os.path.join(RESULTS_FOLDER, "emotion_results.csv"),
    "w",
    newline="",
    encoding="utf-8"
) as file:

    writer = csv.DictWriter(file, fieldnames=columns)

    writer.writeheader()
    writer.writerows(records)


# Performance summary

print("\n" + "=" * 50)
print("MODEL EVALUATION SUMMARY")
print("=" * 50)

print("Total test images:", len(reference_labels))
print("Processed images:", processed_images)
print("Expected faces:", total_expected)
print("Detected faces:", total_detected)
print("Images with correct face count:", matching_face_counts)
print("Evaluated faces:", evaluated_faces)
print("Correct predictions:", correct_predictions)

if evaluated_faces > 0:

    accuracy = correct_predictions / evaluated_faces * 100

    print(f"Sample classification accuracy: {accuracy:.2f}%")

if inference_times:

    average_time = sum(inference_times) / len(inference_times)

    print(f"Average inference time: {average_time:.3f} seconds")

print("\nResults saved in the results folder.")

# ==================================================
# PART 1.4 - EMOTION DISTRIBUTION VISUALIZATION
# ==================================================

import matplotlib.pyplot as plt
from collections import Counter

predictions = []

for record in records:

    if record.get("Prediction") in EMOTIONS:
        predictions.append(record["Prediction"])

emotion_counts = Counter(predictions)

counts = [emotion_counts[emotion] for emotion in EMOTIONS]

print("\n--- EMOTION DISTRIBUTION ---")

for emotion, count in zip(EMOTIONS, counts):
    print(f"{emotion}: {count}")

plt.figure(figsize=(10, 6))

bars = plt.bar(
    EMOTIONS,
    counts,
    color="steelblue",
    edgecolor="black"
)

plt.bar_label(bars)

plt.title("Distribution of Detected Emotions")
plt.xlabel("Emotion")
plt.ylabel("Number of Faces")

plt.yticks(range(0, max(counts) + 2))
plt.grid(axis="y", alpha=0.3)

plt.tight_layout()

plt.savefig(
    os.path.join(RESULTS_FOLDER, "emotion_distribution.png"),
    dpi=300
)

plt.show()


# ==================================================
# PART 2.1 - LLM INTEGRATION
# ==================================================

from ultralytics import YOLO
from groq import Groq
from dotenv import load_dotenv
import json

load_dotenv()

client = Groq(
    api_key=os.getenv("GROQ_API_KEY")
)

LLM_MODEL = "openai/gpt-oss-20b"

object_model = YOLO("yolo11n.pt")


# Object detection function

def detect_objects(image_path):

    result = object_model.predict(
        source=image_path,
        conf=0.25,
        device="cpu",
        verbose=False
    )[0]

    objects = []

    for class_id in result.boxes.cls.tolist():

        object_name = result.names[int(class_id)]
        objects.append(object_name)

    return dict(Counter(objects))


# LLM response generation

def generate_description(objects, emotions):

    prompt = (
        f"Detected objects and counts: {objects}. "
        f"Predicted facial expressions: {emotions}. "
        "Write a short descriptive paragraph of the image "
        "in 2-3 sentences. "
        "Use only the provided information. "
        "Do not invent objects, actions or emotions. "
        "Treat facial expressions as model predictions."
    )

    response = client.chat.completions.create(

        model=LLM_MODEL,

        messages=[
            {
                "role": "user",
                "content": prompt
            }
        ],

        temperature=0.2,
        max_completion_tokens=1024
    )

    description = response.choices[0].message.content

    if not description or not description.strip():
        raise ValueError("Empty LLM response.")

    return description.strip()


# Process all seven test images

llm_records = []

print("\n--- LLM RESPONSE GENERATION ---")

for filename in reference_labels:

    image_path = os.path.join(
        IMAGE_FOLDER, filename
    )

    emotions = [
        record["Prediction"]
        for record in records
        if record.get("Image") == filename
        and record.get("Prediction") in EMOTIONS
    ]

    objects = {}
    description = ""
    elapsed = ""
    status = "Success"

    print("\n" + "=" * 50)
    print("IMAGE:", filename)

    try:

        objects = detect_objects(image_path)

        print("Detected objects:", objects)
        print("Predicted expressions:", emotions)

        start = time.perf_counter()

        description = generate_description(
            objects, emotions
        )

        elapsed = time.perf_counter() - start

        print("\nLLM Description:")
        print(description)

        print(f"\nResponse time: {elapsed:.3f} seconds")

    except Exception as error:

        status = str(error)
        print("Error:", error)

    llm_records.append({

        "Image": filename,

        "Detected_Objects": json.dumps(objects),

        "Predicted_Emotions": json.dumps(emotions),

        "LLM_Description": description,

        "Response_Time_s": elapsed,

        "Status": status
    })


# Save LLM results

with open(
    os.path.join(RESULTS_FOLDER, "llm_results.csv"),
    "w",
    newline="",
    encoding="utf-8-sig"
) as file:

    writer = csv.DictWriter(

        file,

        fieldnames=[
            "Image",
            "Detected_Objects",
            "Predicted_Emotions",
            "LLM_Description",
            "Response_Time_s",
            "Status"
        ]
    )

    writer.writeheader()
    writer.writerows(llm_records)

print("\nLLM results saved successfully.")


# ==================================================
# PART 2.2 - PROMPT DESIGN AND COMPARISON
# ==================================================

comparison_records = []

print("\n--- PROMPT COMPARISON ---")

for record in llm_records:

    if record["Status"] != "Success":
        continue

    filename = record["Image"]

    objects = json.loads(
        record["Detected_Objects"]
    )

    emotions = json.loads(
        record["Predicted_Emotions"]
    )

    # Prompt A - Basic

    prompt_a = (
        f"Detected objects and counts: {objects}. "
        f"Predicted facial expressions: {emotions}. "
        "Describe the image."
    )

    # Prompt B - Structured

    prompt_b = (
        f"Detected objects and counts: {objects}. "
        f"Predicted facial expressions: {emotions}. "
        "Write a short descriptive paragraph of the image "
        "in 2-3 sentences. "
        "Use only the provided information. "
        "Do not invent objects, actions or emotions. "
        "Treat facial expressions as model predictions."
    )

    try:

        start = time.perf_counter()

        response = client.chat.completions.create(

            model=LLM_MODEL,

            messages=[
                {
                    "role": "user",
                    "content": prompt_a
                }
            ],

            temperature=0.2,
            max_completion_tokens=1024
        )

        response_a = response.choices[0].message.content

        time_a = time.perf_counter() - start

        if not response_a or not response_a.strip():
            raise ValueError("Empty LLM response.")

        response_a = response_a.strip()

        # Reuse the structured prompt response

        response_b = record["LLM_Description"]

        time_b = record["Response_Time_s"]

        print("\n" + "=" * 50)
        print("IMAGE:", filename)

        print("\nPrompt A - Basic:")
        print(response_a)

        print("\nPrompt B - Structured:")
        print(response_b)

        comparison_records.append({

            "Image": filename,

            "Detected_Objects": record["Detected_Objects"],

            "Predicted_Emotions": record["Predicted_Emotions"],

            "Prompt_A": prompt_a,

            "Prompt_B": prompt_b,

            "Response_A": response_a,

            "Response_B": response_b,

            "Words_A": len(response_a.split()),

            "Words_B": len(response_b.split()),

            "Time_A_s": round(time_a, 3),

            "Time_B_s": round(float(time_b), 3),

            "Status": "Success"
        })

    except Exception as error:

        print("Error:", error)

        comparison_records.append({
            "Image": filename,
            "Status": str(error)
        })


# Save prompt comparison results

with open(
    os.path.join(RESULTS_FOLDER, "prompt_comparison.csv"),
    "w",
    newline="",
    encoding="utf-8-sig"
) as file:

    writer = csv.DictWriter(

        file,

        fieldnames=[
            "Image",
            "Detected_Objects",
            "Predicted_Emotions",
            "Prompt_A",
            "Prompt_B",
            "Response_A",
            "Response_B",
            "Words_A",
            "Words_B",
            "Time_A_s",
            "Time_B_s",
            "Status"
        ]
    )

    writer.writeheader()
    writer.writerows(comparison_records)

print("\nPrompt comparison results saved successfully.")