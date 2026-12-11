import argparse
import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import cv2
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image
from prefect import flow, task
from ultralytics import YOLO

from src.photo_type import classify_image


FRONT_KEYWORDS = {
    "fender",
    "front-bumper",
    "front-door",
    "front-wheel",
    "front-window",
    "grille",
    "headlight",
    "hood",
    "windshield",
}

BACK_KEYWORDS = {
    "back-bumper",
    "back-door",
    "back-wheel",
    "back-window",
    "back-windshield",
    "quarter-panel",
    "tail-light",
    "trunk",
}


@dataclass
class OrientationResult:
    front: bool | None
    right: bool | None


@task
def load_detector(model_path: Path) -> YOLO:
    model_path = model_path.expanduser().resolve()
    if not model_path.is_file():
        raise FileNotFoundError(f"YOLO model not found: {model_path}")
    return YOLO(str(model_path))


@task
def list_exterior_images(
    base_path: Path,
    case_index: int,
    case_name: str | None = None,
) -> tuple[Path, list[Path]]:
    base_path = base_path.expanduser().resolve()
    if not base_path.is_dir():
        raise FileNotFoundError(f"Data directory not found: {base_path}")

    if case_name:
        case_path = base_path / case_name
    else:
        cases = sorted(path for path in base_path.iterdir() if path.is_dir())
        if not cases:
            raise ValueError(f"No cases found in {base_path}")
        if case_index < 0 or case_index >= len(cases):
            raise IndexError(
                f"case_index={case_index} is outside the available range "
                f"0..{len(cases) - 1}"
            )
        case_path = cases[case_index]

    if not case_path.is_dir():
        raise FileNotFoundError(f"Case directory not found: {case_path}")

    extensions = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
    images = sorted(
        path
        for path in case_path.rglob("*")
        if path.is_file() and path.suffix.lower() in extensions
    )
    if not images:
        raise ValueError(f"No images found in {case_path}")

    return case_path, images


@task
def filter_exterior_images(images: list[Path]) -> list[Path]:
    exterior_images: list[Path] = []
    for image_path in images:
        label_id, label = classify_image(str(image_path), plot=False)
        if label_id == 0:
            exterior_images.append(image_path)
    if not exterior_images:
        raise ValueError("Photo-type classifier found no exterior car images")
    return exterior_images


@task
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


@task
def get_orientation(
    yolo_result: Any,
    confidence_threshold: float = 0.4,
) -> OrientationResult:
    boxes = yolo_result.boxes
    if boxes is None or len(boxes) == 0:
        return OrientationResult(front=None, right=None)

    xywh = boxes.xywh.cpu().numpy()
    confidences = boxes.conf.cpu().numpy()
    class_ids = boxes.cls.cpu().numpy().astype(int)

    front_x_coords: list[float] = []
    back_x_coords: list[float] = []
    front_classes: set[str] = set()
    back_classes: set[str] = set()

    for (x_center, _y_center, _width, _height), confidence, class_id in zip(
        xywh,
        confidences,
        class_ids,
    ):
        if confidence < confidence_threshold:
            continue

        class_name = str(yolo_result.names[class_id]).lower()
        if class_name in FRONT_KEYWORDS:
            front_classes.add(class_name)
            front_x_coords.append(float(x_center))
        elif class_name in BACK_KEYWORDS:
            back_classes.add(class_name)
            back_x_coords.append(float(x_center))

    if not front_x_coords and not back_x_coords:
        return OrientationResult(front=None, right=None)
    if not front_x_coords:
        return OrientationResult(front=False, right=None)
    if not back_x_coords:
        return OrientationResult(front=True, right=None)

    result = OrientationResult(front=None, right=None)
    if "windshield" in front_classes or "hood" in front_classes:
        result.front = True
    elif "back-windshield" in back_classes or "trunk" in back_classes:
        result.front = False

    average_front_x = sum(front_x_coords) / len(front_x_coords)
    average_back_x = sum(back_x_coords) / len(back_x_coords)
    result.right = average_back_x < average_front_x
    return result


@task
def save_detection_report(
    case_path: Path,
    images: list[Path],
    results: list[Any],
    orientations: list[OrientationResult],
    output_dir: Path,
) -> tuple[Path, Path]:
    output_dir = output_dir.expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    detections: list[dict[str, Any]] = []
    for image_path, yolo_result, orientation in zip(
        images,
        results,
        orientations,
    ):
        detected_parts: list[dict[str, Any]] = []
        boxes = yolo_result.boxes
        if boxes is not None:
            xyxy = boxes.xyxy.cpu().numpy()
            confidences = boxes.conf.cpu().numpy()
            class_ids = boxes.cls.cpu().numpy().astype(int)
            for (x1, y1, x2, y2), confidence, class_id in zip(
                xyxy,
                confidences,
                class_ids,
            ):
                detected_parts.append(
                    {
                        "class": str(yolo_result.names[class_id]),
                        "confidence": float(confidence),
                        "box": [float(x1), float(y1), float(x2), float(y2)],
                    }
                )

        detections.append(
            {
                "image": str(image_path.resolve()),
                "orientation": asdict(orientation),
                "detections": detected_parts,
            }
        )

        stem = f"{len(detections):03d}_{image_path.stem}"
        annotated_boxes = yolo_result.plot()
        annotated_masks = yolo_result.plot(boxes=False)
        cv2.imwrite(
            str(output_dir / f"{stem}_boxes.jpg"),
            annotated_boxes,
        )
        cv2.imwrite(
            str(output_dir / f"{stem}_masks.jpg"),
            annotated_masks,
        )

        original = np.array(Image.open(image_path).convert("RGB"))
        fig, axes = plt.subplots(1, 3, figsize=(15, 5))
        axes[0].imshow(original)
        axes[1].imshow(cv2.cvtColor(annotated_masks, cv2.COLOR_BGR2RGB))
        axes[2].imshow(cv2.cvtColor(annotated_boxes, cv2.COLOR_BGR2RGB))
        for axis in axes:
            axis.axis("off")
        fig.suptitle(
            f"{image_path.name} | "
            f"front={orientation.front} | right={orientation.right}"
        )
        fig.tight_layout()
        fig.savefig(output_dir / f"{stem}_report.jpg", dpi=150)
        plt.close(fig)

    report = {
        "case": str(case_path.resolve()),
        "exterior_images": [str(image.resolve()) for image in images],
        "results": detections,
    }
    report_path = output_dir / "report.json"
    report_path.write_text(
        json.dumps(report, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    return report_path, output_dir


@flow(name="Parts detector")
def parts_detector_flow(
    base_path: str = "data/damage_data/damaged_data",
    case_index: int = 0,
    case_name: str | None = None,
    model_path: str = "weights/part_detector_best.pt",
    output_dir: str = "output/parts_detector",
    confidence: float = 0.55,
    iou: float = 0.8,
    orientation_confidence: float = 0.4,
) -> dict[str, str]:
    project_root = Path(__file__).resolve().parents[1]

    base_path_value = Path(base_path)
    if not base_path_value.is_absolute():
        base_path_value = project_root / base_path_value

    model_path_value = Path(model_path)
    if not model_path_value.is_absolute():
        model_path_value = project_root / model_path_value

    output_dir_value = Path(output_dir)
    if not output_dir_value.is_absolute():
        output_dir_value = project_root / output_dir_value

    case_path, raw_images = list_exterior_images(
        base_path_value,
        case_index,
        case_name,
    )
    exterior_images = filter_exterior_images(raw_images)
    model = load_detector(model_path_value)
    results = predict_parts(model, exterior_images, confidence, iou)
    orientations = [
        get_orientation(result, orientation_confidence) for result in results
    ]
    report_path, saved_output_dir = save_detection_report(
        case_path,
        exterior_images,
        results,
        orientations,
        output_dir_value,
    )

    return {
        "report": str(report_path),
        "output_dir": str(saved_output_dir),
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run the parts detector Prefect flow")
    parser.add_argument("--base-path", default="data/damage_data/damaged_data")
    parser.add_argument("--case-index", type=int, default=0)
    parser.add_argument("--case-name")
    parser.add_argument("--model-path", default="weights/part_detector_best.pt")
    parser.add_argument("--output-dir", default="output/parts_detector")
    parser.add_argument("--confidence", type=float, default=0.55)
    parser.add_argument("--iou", type=float, default=0.8)
    parser.add_argument("--orientation-confidence", type=float, default=0.4)
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    result = parts_detector_flow(
        base_path=args.base_path,
        case_index=args.case_index,
        case_name=args.case_name,
        model_path=args.model_path,
        output_dir=args.output_dir,
        confidence=args.confidence,
        iou=args.iou,
        orientation_confidence=args.orientation_confidence,
    )
    print(json.dumps(result, ensure_ascii=False, indent=2))
