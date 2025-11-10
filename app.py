# app.py
import gradio as gr
from transformers import pipeline
from PIL import Image
import numpy as np

emotion_model = pipeline("image-classification", model="trpakov/vit-face-expression")

def find_biggest_smile(images):
    if images is None or len(images) == 0:
        return None, "No images uploaded."

    smile_scores = []
    processed_images = [] 

    for entry in images:
        media, caption = entry if isinstance(entry, tuple) and len(entry) == 2 else (entry, None)

        if isinstance(media, Image.Image):
            img = media
        elif isinstance(media, np.ndarray):
            img = Image.fromarray(media)
        elif isinstance(media, str):
            img = Image.open(media)
        else:
            return None, "Unsupported image format."

        processed_images.append(img)

        preds = emotion_model(img)
        smile_score = 0.0
        for p in preds:
            if "happy" in p["label"].lower():
                smile_score = p["score"]
        smile_scores.append(smile_score)

    max_idx = smile_scores.index(max(smile_scores))
    best_image = processed_images[max_idx]
    best_score = smile_scores[max_idx]

    return best_image, f"Biggest smile score: {best_score:.2f}"

demo = gr.Interface(
    fn=find_biggest_smile,
    inputs=gr.Gallery(
        label="Upload your photos",
        type="pil",          
        file_types=["image"],
        columns=3,          
        show_label=True
    ),
    outputs=[
        gr.Image(label="Biggest Smile"),
        gr.Text(label="Smile Score")
    ],
    title="Smiley",
    description="Upload several photos (gallery) and the one with the biggest smile will be shown."
)

if __name__ == "__main__":
    demo.launch(server_name="0.0.0.0", server_port=7860)
