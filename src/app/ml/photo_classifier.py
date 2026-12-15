from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Any, Callable

import cv2
import torch
from pydantic import BaseModel
from transformers import AutoModel, AutoProcessor
from transformers.processing_utils import ProcessorMixin
from transformers.modeling_utils import PreTrainedModel

from src.app.ml.s3 import ImagePath

PHOTO_CLASSIFICATION_TEXTS = [
    "A photo of a car exterior showing whole car body",
    "A photo of a car interior",
    "A photo of a car engine",
    "A document containing text",
    "A photo of an unrelated object",
]


MODEL = "google/siglip2-base-patch16-256"


@dataclass(frozen=True)
class ImageClassifierModel:
    preprocessor: ProcessorMixin
    model: PreTrainedModel
    device: str


class ImageClassificationResult(BaseModel):
    img_uri: str
    label: int


class BatchImageClassificationResult(BaseModel):
    texts: list[str]
    results: list[ImageClassificationResult]


def load_photo_classifier() -> ImageClassifierModel:
    processor = AutoProcessor.from_pretrained(MODEL)
    model = AutoModel.from_pretrained(MODEL)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    return ImageClassifierModel(processor, model.to(device).eval(), device)


def classify_image(
    image_paths: list[ImagePath], classifier: ImageClassifierModel
) -> BatchImageClassificationResult:
    if len(image_paths) == 0:
        raise ValueError("No images provided for classification")

    loaded_images: list[Any] = []
    for image_path in image_paths:
        image = cv2.imread(image_path.path)
        if image is None:
            raise ValueError(f"Image {image_path.path!s} not found")
        loaded_images.append(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))

    inputs = classifier.preprocessor(
        text=PHOTO_CLASSIFICATION_TEXTS,
        images=loaded_images,
        padding="max_length",  # pyright: ignore[reportCallIssue]
        return_tensors="pt",  # pyright: ignore[reportCallIssue]
    ).to(classifier.device)

    with torch.no_grad():
        outputs = classifier.model(**inputs)

    scores = outputs.logits_per_image

    return BatchImageClassificationResult(
        texts=list(PHOTO_CLASSIFICATION_TEXTS),
        results=[
            ImageClassificationResult(img_uri=image_path.uri, label=label_id)
            for image_path, label_id in zip(
                image_paths,
                scores.argmax(dim=1).tolist(),
            )
        ],
    )
