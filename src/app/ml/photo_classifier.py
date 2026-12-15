from functools import lru_cache
from pathlib import Path
from typing import Any, Callable

import cv2
import torch
from pydantic import BaseModel


PHOTO_CLASSIFICATION_TEXTS = [
    "A photo of a car exterior showing whole car body",
    "A photo of a car interior",
    "A photo of a car engine",
    "A document containing text",
    "A photo of an unrelated object",
]


MODEL = "google/siglip2-base-patch16-256"


class ImageClassificationResult(BaseModel):
    img_uri: str
    label: int


class BatchImageClassificationResult(BaseModel):
    texts: list[str]
    results: list[ImageClassificationResult]


PhotoClassifier = Callable[
    [list[tuple[str, str]]],
    BatchImageClassificationResult,
]


@lru_cache(maxsize=1)
def _load_model() -> tuple[Any, Any, str]:
    from transformers import AutoModel, AutoProcessor

    processor = AutoProcessor.from_pretrained(MODEL)
    model = AutoModel.from_pretrained(MODEL)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    return processor, model.to(device).eval(), device


def load_photo_classifier() -> PhotoClassifier:
    return classify_image


def classify_image(
    images: list[tuple[str, str]],
) -> BatchImageClassificationResult:
    if not images:
        raise ValueError("No images provided for classification")

    loaded_images: list[Any] = []
    for image_path, _img_uri in images:
        image = cv2.imread(image_path)
        if image is None:
            raise ValueError(f"Image {image_path!s} not found")
        loaded_images.append(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))

    processor, model, device = _load_model()
    inputs = processor(
        text=PHOTO_CLASSIFICATION_TEXTS,
        images=loaded_images,
        padding="max_length",
        return_tensors="pt",
    ).to(device)

    with torch.no_grad():
        outputs = model(**inputs)

    scores = outputs.logits_per_image

    return BatchImageClassificationResult(
        texts=list(PHOTO_CLASSIFICATION_TEXTS),
        results=[
            ImageClassificationResult(img_uri=img_uri, label=label_id)
            for (_image_path, img_uri), label_id in zip(
                images,
                scores.argmax(dim=1).tolist(),
            )
        ],
    )


def filter_exterior_images(
    images: list[Path],
    classifier: PhotoClassifier | None = None,
) -> list[Path]:
    if classifier is None:
        classifier = load_photo_classifier()

    classification = classifier(
        [(str(image_path), str(image_path)) for image_path in images]
    )
    exterior_images = [
        image_path
        for image_path, result in zip(images, classification.results)
        if result.label == 0
    ]
    if not exterior_images:
        raise ValueError("Photo-type classifier found no exterior car images")
    return exterior_images
