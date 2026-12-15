import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

from app.ml import parts_detector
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
                side_effect=[
                    (0, "exterior"),
                    (1, "interior"),
                    (2, "engine"),
                ]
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

            self.assertEqual(classifier.call_count, 3)
            self.assertEqual(
                uploaded_json,
                {
                    "texts": parts_detector.PHOTO_CLASSIFICATION_TEXTS,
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


if __name__ == "__main__":
    unittest.main()
