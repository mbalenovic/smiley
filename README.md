# Smiley — Find the Biggest Smile!

A simple AI web app built with **Gradio** and **Hugging Face Transformers** that scans multiple uploaded photos and picks the one with the _biggest smile_.

Powered by the `trpakov/vit-face-expression` model for facial emotion recognition.

---

## Features

- Upload multiple photos at once
- Automatically detects the happiest (smiling) photo
- Shows the smile score (confidence level)
- Runs locally or in a Docker container
- Lightweight and easy to deploy

---

## Tech Stack

- [Gradio](https://gradio.app) — Web UI framework for ML apps
- [Hugging Face Transformers](https://huggingface.co/transformers) — Emotion detection model
- [Pillow (PIL)](https://python-pillow.org) — Image processing
- [NumPy](https://numpy.org) — Array manipulation
- [Python 3.10+](https://www.python.org)

---

## Run in Docker

1. Build the Docker image
   `docker build -t smiley .`

2. Run the container
   `docker run -p 7860:7860 smiley`

Now open:
http://localhost:7860

---
