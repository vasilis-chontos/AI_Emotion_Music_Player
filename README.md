# AI Emotion Music Player

## Project Overview

This project is an AI-based image analysis and music
recommendation application developed as part of the
Artificial Intelligence MSc coursework.

The system detects objects, recognises facial expressions,
generates image descriptions and recommends music genres
using a Large Language Model (LLM).

## Technologies

- Python 3.11
- TensorFlow and DeepFace
- RetinaFace
- YOLO11n
- GPT-OSS-20B via Groq API
- Flask
- HTML and CSS
- OpenCV
- Matplotlib

## Main Features

- Face detection and facial expression classification
- Recognition of seven basic facial expression categories
- Confidence scores and bounding boxes
- Object detection
- AI-generated image descriptions
- Music genre recommendations
- Emotion distribution visualisation
- Prompt comparison and evaluation
- Responsive web interface
- Error handling for invalid image uploads

## Project Structure

- main.py: Model implementation, evaluation,
  visualisation and LLM experiments.
- app.py: Flask web application.
- templates/index.html: Web interface.
- requirements.txt: Required Python libraries.

## Installation

Clone the repository:

```bash
git clone https://github.com/vasilis-chontos/AI_Emotion_Music_Player.git
cd AI_Emotion_Music_Player
```

Create a virtual environment:

```powershell
python -m venv .venv
.venv\Scripts\activate
```

Install the required libraries:

```bash
pip install -r requirements.txt
```

## API Configuration

Create a local `.env` file in the project directory
and insert your own Groq API key:

```text
GROQ_API_KEY=your_api_key_here
```

Never publish your API key or .env file.

## Run the Web Application

```bash
python app.py
```

Open the following address in your browser:

http://127.0.0.1:5000

Upload a supported image and select Analyze Image.

Pre-trained model weights may be downloaded automatically
during the first execution.

## Run the Model Evaluation

The evaluation script expects seven test images
named image1.jpg to image7.jpg inside a test_images folder.

The original test images are not distributed publicly here.
Use authorised images and update the reference labels
if using a different test dataset.

```bash
python main.py
```

The script generates evaluation results, annotated images,
emotion distribution charts and LLM response comparisons.

Running this script also makes Groq API requests.

## Experimental Results

The model was evaluated using seven diverse images
containing nine faces.

| Metric | Result |
|---|---:|
| Test images | 7 |
| Detected faces | 9 |
| Correct classifications | 4 |
| Sample classification accuracy | 44.44% |
| Average inference time | 8.343 seconds |
| Successful LLM descriptions | 7/7 |

The structured prompt produced shorter and more grounded
responses than the basic prompt.

## Limitations

Facial expression predictions do not necessarily represent
the actual emotional state of individuals.

The evaluation dataset is small and the reference labels
are manually assigned.

Inference performance depends on available hardware,
image resolution and API response times.

The application provides music genre recommendations
rather than direct music playback.

## Availability

This repository provides the source code and local execution
instructions. It is not a live hosted Flask application.

The application was tested locally using Windows
and Python 3.11.

## Author

Vasileios Chontos

MSc Artificial Intelligence
Academic Coursework – 2026/2027
