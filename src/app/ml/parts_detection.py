from pathlib import Path
from typing import Any

from ultralytics import YOLO


def load_detector(model_path: Path) -> YOLO:
    model_path = model_path.expanduser().resolve()
    if not model_path.is_file():
        raise FileNotFoundError(f"YOLO model not found: {model_path}")
    return YOLO(str(model_path))


def predict_parts(
    model: YOLO,
    images: list[Path],
    confidence: float,
    iou: float,
) -> list[Any]:
    return model.predict(
        source=[str(image) for image in images],
        conf=confidence,
        iou=iou,
        verbose=False,
    )
