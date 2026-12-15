import argparse
import json
import tempfile
from dataclasses import asdict
from pathlib import Path
from typing import Any

import cv2
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image
from ultralytics import YOLO

from app.common.storage import s3_client
from app.ml.orientation import OrientationResult, get_orientation
from app.ml.parts_detection import load_detector, predict_parts
from app.ml.photo_classifier import (
    PHOTO_CLASSIFICATION_TEXTS,
    BatchImageClassificationResult,
    ImageClassificationResult,
    PhotoClassifier,
    filter_exterior_images,
    load_photo_classifier,
)
from app.ml.s3 import (
    download_uploaded_images,
    download_uploaded_images_with_uris,
    upload_file,
    upload_output_files,
)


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


def save_classification_report(
    result: BatchImageClassificationResult,
    output_dir: Path,
) -> Path:
    output_dir = output_dir.expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    report_path = output_dir / "classification.json"
    report_path.write_text(
        result.model_dump_json(indent=2),
        encoding="utf-8",
    )
    return report_path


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
    classifier: PhotoClassifier | None = None,
) -> dict[str, Any]:
    project_root = Path(__file__).resolve().parents[3]
    detector_path = Path(model_path)
    if not detector_path.is_absolute():
        detector_path = project_root / detector_path

    with tempfile.TemporaryDirectory(prefix=f"parts-{job_id}-") as temp_dir:
        work_dir = Path(temp_dir)
        uploaded_images = download_uploaded_images_with_uris(
            bucket,
            input_prefix,
            work_dir / "input",
        )
        classifier = classifier or load_photo_classifier()
        classification = BatchImageClassificationResult(
            texts=list(PHOTO_CLASSIFICATION_TEXTS),
            results=[
                ImageClassificationResult(
                    img_uri=image.uri,
                    label=classifier(str(image.path), plot=False)[0],
                )
                for image in uploaded_images
            ],
        )
        classification_path = save_classification_report(
            classification,
            work_dir / "output",
        )
        classification_key = upload_file(
            s3_client(),
            bucket,
            output_prefix,
            classification_path,
        )
        classification_path.unlink()
        exterior_images = [
            image.path
            for image, result in zip(uploaded_images, classification.results)
            if result.label == 0
        ]
        if not exterior_images:
            raise ValueError("Photo-type classifier found no exterior car images")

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
        "classification_key": classification_key,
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
