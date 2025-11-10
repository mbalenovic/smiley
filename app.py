# app.py
import gradio as gr
from transformers import pipeline
from PIL import Image
import numpy as np

# Load the emotion recognition model
emotion_model = pipeline("image-classification", model="trpakov/vit-face-expression")

def find_biggest_smile(images):
    """
    Given a list of images uploaded via Gradio Gallery, return
    the one with the biggest smile and its score.
    """
    if images is None or len(images) == 0:
        return None, "No images uploaded."

    smile_scores = []
    processed_images = []  # store PIL images for output

    for entry in images:
        # According to docs, each entry could be:
        # (PIL.Image.Image, caption) or (np.ndarray, caption) or (str/filepath, caption)
        media, caption = entry if isinstance(entry, tuple) and len(entry) == 2 else (entry, None)

        # Convert to PIL.Image if needed
        if isinstance(media, Image.Image):
            img = media
        elif isinstance(media, np.ndarray):
            img = Image.fromarray(media)
        elif isinstance(media, str):
            # filepath or url
            img = Image.open(media)
        else:
            # unsupported type
            return None, "Unsupported image format."

        processed_images.append(img)

        # Run prediction
        preds = emotion_model(img)
        smile_score = 0.0
        for p in preds:
            if "happy" in p["label"].lower():
                smile_score = p["score"]
        smile_scores.append(smile_score)

    # Pick the image index with maximum smile score
    max_idx = smile_scores.index(max(smile_scores))
    best_image = processed_images[max_idx]
    best_score = smile_scores[max_idx]

    return best_image, f"Biggest smile score: {best_score:.2f}"

# Build the Gradio interface
demo = gr.Interface(
    fn=find_biggest_smile,
    inputs=gr.Gallery(
        label="Upload your photos",
        type="pil",          # ensures the images come as PIL.Image.Image objects
        file_types=["image"],# limit uploader to image files
        columns=3,           # show three images per row
        show_label=True
    ),
    outputs=[
        gr.Image(label="Biggest Smile"),
        gr.Text(label="Smile Score")
    ],
    title="😊 Smile Finder",
    description="Upload several photos (gallery) and the one with the biggest smile will be shown."
)

if __name__ == "__main__":
    demo.launch(share=False, ssr_mode=False)
