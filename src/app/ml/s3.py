import mimetypes
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from app.common.storage import s3_client


@dataclass(frozen=True)
class UploadedImage:
    path: Path
    uri: str


def download_uploaded_images(
    bucket: str,
    input_prefix: str,
    destination: Path,
) -> list[Path]:
    return [
        image.path
        for image in download_uploaded_images_with_uris(
            bucket,
            input_prefix,
            destination,
        )
    ]


def download_uploaded_images_with_uris(
    bucket: str,
    input_prefix: str,
    destination: Path,
) -> list[UploadedImage]:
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

    images: list[UploadedImage] = []
    for index, key in enumerate(keys, start=1):
        image_path = destination / f"{index:03d}_{Path(key).name}"
        client.download_file(bucket, key, str(image_path))
        images.append(UploadedImage(image_path, f"s3://{bucket}/{key}"))
    return images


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
        object_keys.append(upload_file(client, bucket, output_prefix, path))
    return object_keys


def upload_file(
    client: Any,
    bucket: str,
    output_prefix: str,
    path: Path,
) -> str:
    key = f"{output_prefix.rstrip('/')}/{path.name}"
    content_type = mimetypes.guess_type(path.name)[0] or "application/octet-stream"
    client.upload_file(
        str(path),
        bucket,
        key,
        ExtraArgs={"ContentType": content_type},
    )
    return key
