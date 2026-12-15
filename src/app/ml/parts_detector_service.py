import os
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import bentoml

from app.ml.parts_detector import (
    load_detector,
    run_uploaded_parts_detector,
)
from app.ml.photo_classifier import load_photo_classifier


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
            load_photo_classifier,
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
