import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import torch

from app.ml import parts_detector
from app.ml.photo_classifier import (
    PHOTO_CLASSIFICATION_TEXTS,
    BatchImageClassificationResult,
    ImageClassificationResult,
    classify_image,
)
from app.ml.s3 import UploadedImage


class UploadedImageClassificationTest(unittest.TestCase):
    def test_saves_classification_for_every_uploaded_image(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            temp_path = Path(temp_dir)
            uploaded_images = [
                UploadedImage(temp_path / "001.jpg", "s3://bucket/input/001.jpg"),
                UploadedImage(temp_path / "002.jpg", "s3://bucket/input/002.jpg"),
                UploadedImage(temp_path / "003.jpg", "s3://bucket/input/003.jpg"),
            ]
            classifier = Mock(
                return_value=BatchImageClassificationResult(
                    texts=PHOTO_CLASSIFICATION_TEXTS,
                    results=[
                        ImageClassificationResult(
                            img_uri="s3://bucket/input/001.jpg",
                            label=0,
                        ),
                        ImageClassificationResult(
                            img_uri="s3://bucket/input/002.jpg",
                            label=1,
                        ),
                        ImageClassificationResult(
                            img_uri="s3://bucket/input/003.jpg",
                            label=2,
                        ),
                    ],
                )
            )
            uploaded_json = {}

            def upload_classification(
                _client: object,
                _bucket: str,
                _output_prefix: str,
                path: Path,
            ) -> str:
                uploaded_json.update(json.loads(path.read_text(encoding="utf-8")))
                return "jobs/job/output/classification.json"

            def save_detection_report(
                _case_path: Path,
                _images: list[Path],
                _results: list[object],
                _orientations: list[object],
                output_dir: Path,
                **_kwargs: object,
            ) -> tuple[Path, Path]:
                output_dir.mkdir(parents=True, exist_ok=True)
                report_path = output_dir / "report.json"
                report_path.write_text("{}", encoding="utf-8")
                return report_path, output_dir

            with (
                patch.object(
                    parts_detector,
                    "download_uploaded_images_with_uris",
                    return_value=uploaded_images,
                ),
                patch.object(parts_detector, "s3_client", return_value=Mock()),
                patch.object(
                    parts_detector,
                    "upload_file",
                    side_effect=upload_classification,
                ),
                patch.object(
                    parts_detector,
                    "upload_output_files",
                    return_value=["jobs/job/output/report.json"],
                ),
                patch.object(parts_detector, "predict_parts", return_value=[]),
                patch.object(
                    parts_detector,
                    "save_detection_report",
                    side_effect=save_detection_report,
                ),
            ):
                result = parts_detector.run_uploaded_parts_detector(
                    job_id="job",
                    bucket="bucket",
                    input_prefix="input/",
                    output_prefix="jobs/job/output",
                    detector=Mock(),
                    classifier=classifier,
                )

            classifier.assert_called_once_with(
                [
                    (str(uploaded_images[0].path), uploaded_images[0].uri),
                    (str(uploaded_images[1].path), uploaded_images[1].uri),
                    (str(uploaded_images[2].path), uploaded_images[2].uri),
                ]
            )
            self.assertEqual(
                uploaded_json,
                {
                    "texts": PHOTO_CLASSIFICATION_TEXTS,
                    "results": [
                        {
                            "img_uri": "s3://bucket/input/001.jpg",
                            "label": 0,
                        },
                        {
                            "img_uri": "s3://bucket/input/002.jpg",
                            "label": 1,
                        },
                        {
                            "img_uri": "s3://bucket/input/003.jpg",
                            "label": 2,
                        },
                    ],
                },
            )
            self.assertEqual(
                result["classification_key"],
                "jobs/job/output/classification.json",
            )

    def test_classify_image_processes_all_images_in_one_call(self) -> None:
        processor = Mock()
        processor.return_value.to.return_value = {"inputs": "batch"}
        model = Mock(
            return_value=SimpleNamespace(
                logits_per_image=torch.tensor(
                    [
                        [0.1, 0.9, 0.2, 0.3, 0.4],
                        [0.8, 0.1, 0.2, 0.3, 0.4],
                    ]
                )
            )
        )

        with (
            patch.object(parts_detector.cv2, "imread", return_value=Mock()),
            patch.object(parts_detector.cv2, "cvtColor", return_value=Mock()),
            patch(
                "app.ml.photo_classifier._load_model",
                return_value=(processor, model, "cpu"),
            ),
        ):
            result = classify_image(
                [
                    ("local/001.jpg", "s3://bucket/input/001.jpg"),
                    ("local/002.jpg", "s3://bucket/input/002.jpg"),
                ]
            )

        processor.assert_called_once()
        model.assert_called_once_with(inputs="batch")
        self.assertEqual(
            result.model_dump(),
            {
                "texts": PHOTO_CLASSIFICATION_TEXTS,
                "results": [
                    {
                        "img_uri": "s3://bucket/input/001.jpg",
                        "label": 1,
                    },
                    {
                        "img_uri": "s3://bucket/input/002.jpg",
                        "label": 0,
                    },
                ],
            },
        )


if __name__ == "__main__":
    unittest.main()
