import cv2
import numpy as np
import torch
from matplotlib import pyplot as plt
from transformers import AutoModel, AutoProcessor

MODEL = "google/siglip2-base-patch16-256"

embedding_processor = AutoProcessor.from_pretrained(MODEL)
embedding_model = AutoModel.from_pretrained(MODEL)

device = "cuda" if torch.cuda.is_available() else "cpu"
model = embedding_model.to(device).eval()


def classify_image(image_path, plot=True):
    image = cv2.imread(image_path)
    if image is None:
        raise ValueError(f"Image {image_path!s} not found")

    image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

    texts = [
        "A photo of a car exterior showing whole car body",
        # "A photo of a car exterior showing cropped car body",
        "A photo of a car interior",
        "A photo of a car engine",
        "A document containing text",
        "A photo of an unrelated object",
    ]

    inputs = embedding_processor(
        text=texts, images=image, padding="max_length", return_tensors="pt"
    ).to(device)

    with torch.no_grad():
        outputs = embedding_model(**inputs)

    scores = outputs.logits_per_image[0]
    probs = scores.softmax(dim=0)

    logits_result = sorted(
        zip(texts, scores.tolist()), key=lambda x: x[1], reverse=True
    )
    probs_result = sorted(zip(texts, probs.tolist()), key=lambda x: x[1], reverse=True)

    if plot:
        _, axes = plt.subplots(nrows=1, ncols=2, figsize=(14, 6))

        axes[0].imshow(image)
        axes[0].axis("off")

        formatted_results = (
            [f"{label}: {score:.3f}" for label, score in probs_result]
            + ["\n"]
            + [f"{label}: {score:.3f}" for label, score in logits_result]
        )
        text = "\n".join(formatted_results)

        axes[1].axis("off")

        axes[1].text(
            0,
            0.5,
            text,
            va="center",
            ha="left",
            transform=axes[1].transAxes,
            fontsize=12,
            family="monospace",
        )

        plt.tight_layout()
        plt.show()

    label_id = np.argmax(probs.cpu().numpy())

    return label_id, texts[label_id]
