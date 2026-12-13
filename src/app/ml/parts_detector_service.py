import argparse
import json
import mimetypes
import os
import tempfile
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Callable

import bentoml
import cv2
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image
from ultralytics import YOLO

from app.common.storage import s3_client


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


def load_detector(model_path: Path) -> YOLO:
    model_path = model_path.expanduser().resolve()
    if not model_path.is_file():
        raise FileNotFoundError(f"YOLO model not found: {model_path}")
    return YOLO(str(model_path))


def _load_photo_classifier() -> Callable[[str, bool], tuple[int, str]]:
    from app.ml.photo_type import classify_image

    return classify_image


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


def filter_exterior_images(
    images: list[Path],
    classifier: Callable[[str, bool], tuple[int, str]] | None = None,
) -> list[Path]:
    if classifier is None:
        from app.ml.photo_type import classify_image

        classifier = classify_image

    exterior_images: list[Path] = []
    for image_path in images:
        label_id, label = classifier(str(image_path), plot=False)
        if label_id == 0:
            exterior_images.append(image_path)
    if not exterior_images:
        raise ValueError("Photo-type classifier found no exterior car images")
    return exterior_images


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


def save_detection_report(
    case_path: Path,
    images: list[Path],
    results: list[Any],
    orientations: list[OrientationResult],
    output_dir: Path,
    artifact_prefix: str | None = None,
    coverage_base_dir: Path | None = None,
) -> tuple[Path, Path]:
    output_dir = output_dir.expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    coverage_base_dir = (
        coverage_base_dir
        or Path(__file__).resolve().parents[3] / "visual" / "car_unwrap" / "base"
    ).expanduser().resolve()

    detections: list[dict[str, Any]] = []
    for index, (image_path, yolo_result, orientation) in enumerate(
        zip(images, results, orientations),
        start=1,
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

        stem = f"{index:03d}_{image_path.stem}"
        annotated_boxes = yolo_result.plot()
        annotated_masks = yolo_result.plot(boxes=False)
        boxes_path = output_dir / f"{stem}_boxes.jpg"
        masks_path = output_dir / f"{stem}_masks.jpg"
        if not cv2.imwrite(str(boxes_path), annotated_boxes):
            raise OSError(f"Could not save detection image: {boxes_path}")
        if not cv2.imwrite(str(masks_path), annotated_masks):
            raise OSError(f"Could not save mask image: {masks_path}")

        coverage_path = output_dir / f"{stem}_coverage.jpg"
        _save_coverage_image(
            yolo_result,
            orientation,
            coverage_base_dir,
            coverage_path,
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
        report_image_path = output_dir / f"{stem}_report.jpg"
        fig.savefig(report_image_path, dpi=150)
        plt.close(fig)

        artifacts = {
            "boxes": f"{artifact_prefix}/{boxes_path.name}"
            if artifact_prefix
            else boxes_path.name,
            "masks": f"{artifact_prefix}/{masks_path.name}"
            if artifact_prefix
            else masks_path.name,
            "report": f"{artifact_prefix}/{report_image_path.name}"
            if artifact_prefix
            else report_image_path.name,
            "coverage": f"{artifact_prefix}/{coverage_path.name}"
            if artifact_prefix
            else coverage_path.name,
        }
        detections.append(
            {
                "image": image_path.name,
                "orientation": asdict(orientation),
                "detections": detected_parts,
                "artifacts": artifacts,
            }
        )

    report = {
        "case": case_path.name,
        "exterior_images": [image.name for image in images],
        "results": detections,
    }
    report_path = output_dir / "report.json"
    report_path.write_text(
        json.dumps(report, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    return report_path, output_dir


def _save_coverage_image(
    yolo_result: Any,
    orientation: OrientationResult,
    base_dir: Path,
    output_path: Path,
) -> None:
    base_path = base_dir / "base.JPEG"
    base = cv2.imread(str(base_path), cv2.IMREAD_COLOR)
    if base is None:
        raise FileNotFoundError(f"Coverage base image not found: {base_path}")

    coverage = base.copy()
    direction = "right" if orientation.right else "left"
    class_ids = yolo_result.boxes.cls.cpu().numpy().astype(int)
    for class_id in class_ids:
        class_name = str(yolo_result.names[class_id]).capitalize()
        image_paths = []
        if orientation.right is not None:
            image_paths.extend(base_dir.glob(f"{class_name}-{direction}.JPEG"))
        image_paths.extend(base_dir.glob(f"{class_name}.JPEG"))

        for image_path in image_paths:
            overlay = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
            if overlay is None:
                raise OSError(f"Could not load coverage image: {image_path}")
            if overlay.shape != coverage.shape:
                raise ValueError(
                    f"Coverage image size mismatch: {image_path} "
                    f"has {overlay.shape[:2]}, expected {coverage.shape[:2]}"
                )

            foreground = ~np.all(overlay > 100, axis=-1)
            coverage[foreground] = overlay[foreground]

    if not cv2.imwrite(str(output_path), coverage):
        raise OSError(f"Could not save coverage image: {output_path}")


def download_uploaded_images(
    bucket: str,
    input_prefix: str,
    destination: Path,
) -> list[Path]:
    destination.mkdir(parents=True, exist_ok=True)
    client = s3_client()
    paginator = client.get_paginator("list_objects_v2")
    keys = sorted(
        item["Key"]
        for page in paginator.paginate(Bucket=bucket, Prefix=input_prefix)
        for item in page.get("Contents", [])
        if Path(item["Key"]).suffix.lower()
        in {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
    )
    if not keys:
        raise ValueError(f"No supported images found under s3://{bucket}/{input_prefix}")

    image_paths: list[Path] = []
    for index, key in enumerate(keys, start=1):
        image_path = destination / f"{index:03d}_{Path(key).name}"
        client.download_file(bucket, key, str(image_path))
        image_paths.append(image_path)
    return image_paths


def upload_output_files(
    bucket: str,
    output_prefix: str,
    output_dir: Path,
) -> list[str]:
    client = s3_client()
    object_keys: list[str] = []
    for path in sorted(output_dir.iterdir()):
        if not path.is_file():
            continue
        key = f"{output_prefix.rstrip('/')}/{path.name}"
        content_type = mimetypes.guess_type(path.name)[0] or "application/octet-stream"
        client.upload_file(
            str(path),
            bucket,
            key,
            ExtraArgs={"ContentType": content_type},
        )
        object_keys.append(key)
    return object_keys


def run_uploaded_parts_detector(
    job_id: str,
    bucket: str,
    input_prefix: str,
    output_prefix: str,
    model_path: str = "weights/part_detector_best.pt",
    confidence: float = 0.55,
    iou: float = 0.8,
    orientation_confidence: float = 0.4,
    detector: YOLO | None = None,
    classifier: Callable[[str, bool], tuple[int, str]] | None = None,
) -> dict[str, Any]:
    project_root = Path(__file__).resolve().parents[3]
    detector_path = Path(model_path)
    if not detector_path.is_absolute():
        detector_path = project_root / detector_path

    with tempfile.TemporaryDirectory(prefix=f"parts-{job_id}-") as temp_dir:
        work_dir = Path(temp_dir)
        raw_images = download_uploaded_images(
            bucket,
            input_prefix,
            work_dir / "input",
        )
        exterior_images = filter_exterior_images(raw_images, classifier)
        model = detector or load_detector(detector_path)
        results = predict_parts(model, exterior_images, confidence, iou)
        orientations = [
            get_orientation(result, orientation_confidence) for result in results
        ]
        report_path, output_dir = save_detection_report(
            Path(job_id),
            exterior_images,
            results,
            orientations,
            work_dir / "output",
            artifact_prefix=output_prefix.rstrip("/"),
        )
        object_keys = upload_output_files(bucket, output_prefix, output_dir)

    return {
        "job_id": job_id,
        "report_key": f"{output_prefix.rstrip('/')}/{report_path.name}",
        "output_keys": object_keys,
    }


def run_parts_detector(
    base_path: str = "data/damage_data/damaged_data",
    case_index: int = 0,
    case_name: str | None = None,
    model_path: str = "weights/part_detector_best.pt",
    output_dir: str = "output/parts_detector",
    confidence: float = 0.55,
    iou: float = 0.8,
    orientation_confidence: float = 0.4,
) -> dict[str, str]:
    project_root = Path(__file__).resolve().parents[3]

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


@bentoml.service(
    name="parts-detector",
    resources={"gpu": 1},
    traffic={"timeout": 600},
    workers=1,
)
class PartsDetectorService:
    def __init__(self) -> None:
        project_root = Path(__file__).resolve().parents[3]
        model_path = Path(os.getenv("PARTS_MODEL_PATH", "weights/part_detector_best.pt"))
        if not model_path.is_absolute():
            model_path = project_root / model_path

        self._model_executor = ThreadPoolExecutor(
            max_workers=2,
            thread_name_prefix="model-init",
        )
        self._detector_future = self._model_executor.submit(
            load_detector,
            model_path,
        )
        self._classifier_future = self._model_executor.submit(
            _load_photo_classifier,
        )

    @bentoml.on_shutdown
    def shutdown(self) -> None:
        self._model_executor.shutdown(wait=True)

    @bentoml.task(route="/process")
    def process(
        self,
        job_id: str,
        bucket: str,
        input_prefix: str,
        output_prefix: str,
        model_path: str = "weights/part_detector_best.pt",
        confidence: float = 0.55,
        iou: float = 0.8,
        orientation_confidence: float = 0.4,
    ) -> dict[str, Any]:
        detector = self._detector_future.result()
        classifier = self._classifier_future.result()
        return run_uploaded_parts_detector(
            job_id=job_id,
            bucket=bucket,
            input_prefix=input_prefix,
            output_prefix=output_prefix,
            model_path=model_path,
            confidence=confidence,
            iou=iou,
            orientation_confidence=orientation_confidence,
            detector=detector,
            classifier=classifier,
        )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run the parts detector")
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
    result = run_parts_detector(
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
