from functools import lru_cache
from pathlib import Path
from typing import Any, Callable

import cv2
import numpy as np
import torch
from matplotlib import pyplot as plt
from pydantic import BaseModel


PHOTO_CLASSIFICATION_TEXTS = [
    "A photo of a car exterior showing whole car body",
    "A photo of a car interior",
    "A photo of a car engine",
    "A document containing text",
    "A photo of an unrelated object",
]


PhotoClassifier = Callable[[str, bool], tuple[int, str]]

MODEL = "google/siglip2-base-patch16-256"


class ImageClassificationResult(BaseModel):
    img_uri: str
    label: int


class BatchImageClassificationResult(BaseModel):
    texts: list[str]
    results: list[ImageClassificationResult]


@lru_cache(maxsize=1)
def _load_model() -> tuple[Any, Any, str]:
    from transformers import AutoModel, AutoProcessor

    processor = AutoProcessor.from_pretrained(MODEL)
    model = AutoModel.from_pretrained(MODEL)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    return processor, model.to(device).eval(), device


def load_photo_classifier() -> PhotoClassifier:
    return classify_image


def classify_image(image_path: str, plot: bool = True) -> tuple[int, str]:
    image = cv2.imread(image_path)
    if image is None:
        raise ValueError(f"Image {image_path!s} not found")

    image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    processor, model, device = _load_model()
    inputs = processor(
        text=PHOTO_CLASSIFICATION_TEXTS,
        images=image,
        padding="max_length",
        return_tensors="pt",
    ).to(device)

    with torch.no_grad():
        outputs = model(**inputs)

    scores = outputs.logits_per_image[0]
    probs = scores.softmax(dim=0)

    if plot:
        logits_result = sorted(
            zip(PHOTO_CLASSIFICATION_TEXTS, scores.tolist()),
            key=lambda item: item[1],
            reverse=True,
        )
        probs_result = sorted(
            zip(PHOTO_CLASSIFICATION_TEXTS, probs.tolist()),
            key=lambda item: item[1],
            reverse=True,
        )
        _, axes = plt.subplots(nrows=1, ncols=2, figsize=(14, 6))
        axes[0].imshow(image)
        axes[0].axis("off")

        formatted_results = (
            [f"{label}: {score:.3f}" for label, score in probs_result]
            + ["\n"]
            + [f"{label}: {score:.3f}" for label, score in logits_result]
        )
        axes[1].axis("off")
        axes[1].text(
            0,
            0.5,
            "\n".join(formatted_results),
            va="center",
            ha="left",
            transform=axes[1].transAxes,
            fontsize=12,
            family="monospace",
        )
        plt.tight_layout()
        plt.show()

    label_id = int(scores.argmax().item())
    return label_id, PHOTO_CLASSIFICATION_TEXTS[label_id]


def filter_exterior_images(
    images: list[Path],
    classifier: PhotoClassifier | None = None,
) -> list[Path]:
    if classifier is None:
        classifier = load_photo_classifier()

    exterior_images: list[Path] = []
    for image_path in images:
        label_id, _label = classifier(str(image_path), plot=False)
        if label_id == 0:
            exterior_images.append(image_path)
    if not exterior_images:
        raise ValueError("Photo-type classifier found no exterior car images")
    return exterior_images
