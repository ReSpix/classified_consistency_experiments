import json
import logging
import mimetypes
import os
import re
import sqlite3
import uuid
from contextlib import asynccontextmanager, contextmanager
from datetime import datetime, timezone
from pathlib import Path, PureWindowsPath
from typing import Annotated
from uuid import UUID

from botocore.exceptions import ClientError
from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.responses import HTMLResponse, Response
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates
from httpx import AsyncClient, HTTPError
from PIL import Image, UnidentifiedImageError
from starlette.requests import Request

from app.common.storage import s3_client

logger = logging.getLogger(__name__)
WEB_ROOT = Path(__file__).resolve().parent
DATABASE_PATH = Path(os.getenv("APP_DATABASE_PATH", ".local/jobs.sqlite3"))
S3_BUCKET = os.getenv("S3_BUCKET", "parts")
MODEL_PATH = os.getenv("PARTS_MODEL_PATH", "weights/part_detector_best.pt")
BENTOML_URL = os.getenv("BENTOML_URL", "http://parts-detector:3000").rstrip("/")
BENTOML_TIMEOUT = float(os.getenv("BENTOML_TIMEOUT", "600"))
MAX_FILES = 20
MAX_FILE_SIZE = 25 * 1024 * 1024
MAX_TOTAL_SIZE = 100 * 1024 * 1024
ALLOWED_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


@contextmanager
def _database_connection():
    DATABASE_PATH.parent.mkdir(parents=True, exist_ok=True)
    connection = sqlite3.connect(DATABASE_PATH, timeout=10)
    connection.row_factory = sqlite3.Row
    try:
        yield connection
        connection.commit()
    except Exception:
        connection.rollback()
        raise
    finally:
        connection.close()


def _initialize_database() -> None:
    with _database_connection() as connection:
        connection.execute(
            """
            CREATE TABLE IF NOT EXISTS jobs (
                id TEXT PRIMARY KEY,
                task_id TEXT,
                status TEXT NOT NULL,
                error TEXT,
                created_at TEXT NOT NULL
            )
            """
        )
        columns = {
            row["name"]
            for row in connection.execute("PRAGMA table_info(jobs)").fetchall()
        }
        if "task_id" not in columns:
            connection.execute("ALTER TABLE jobs ADD COLUMN task_id TEXT")
            if "flow_run_id" in columns:
                connection.execute(
                    """
                    UPDATE jobs
                    SET status = 'Failed',
                        error = 'Задача создана до перехода на BentoML и не может быть продолжена.'
                    WHERE flow_run_id IS NOT NULL
                    """
                )


def _ensure_s3_bucket() -> None:
    client = s3_client()
    try:
        client.head_bucket(Bucket=S3_BUCKET)
    except ClientError as exc:
        error_code = exc.response.get("Error", {}).get("Code")
        status_code = exc.response.get("ResponseMetadata", {}).get("HTTPStatusCode")
        if error_code not in {"404", "NoSuchBucket", "NotFound"} and status_code != 404:
            raise
        client.create_bucket(Bucket=S3_BUCKET)


@asynccontextmanager
async def lifespan(_: FastAPI):
    _initialize_database()
    _ensure_s3_bucket()
    yield


app = FastAPI(title="Parts detector", lifespan=lifespan)
app.mount("/static", StaticFiles(directory=WEB_ROOT / "static"), name="static")
templates = Jinja2Templates(directory=WEB_ROOT / "templates")


@app.get("/", response_class=HTMLResponse)
def new_task_page(request: Request):
    return templates.TemplateResponse(
        request=request,
        name="index.html",
        context={},
    )


def _validated_uploads(files: list[UploadFile]) -> list[tuple[UploadFile, str, int]]:
    if not files:
        raise HTTPException(status_code=400, detail="Выберите хотя бы одно изображение.")
    if len(files) > MAX_FILES:
        raise HTTPException(
            status_code=400,
            detail=f"Можно загрузить не более {MAX_FILES} изображений за раз.",
        )

    total_size = 0
    validated: list[tuple[UploadFile, str, int]] = []
    for upload in files:
        filename = upload.filename or ""
        extension = PureWindowsPath(filename).suffix.lower()
        if extension not in ALLOWED_EXTENSIONS:
            raise HTTPException(
                status_code=400,
                detail=f"Неподдерживаемый формат файла: {filename or 'без имени'}.",
            )

        upload.file.seek(0, os.SEEK_END)
        size = upload.file.tell()
        upload.file.seek(0)
        if size == 0:
            raise HTTPException(status_code=400, detail=f"Файл {filename} пуст.")
        if size > MAX_FILE_SIZE:
            raise HTTPException(
                status_code=413,
                detail=f"Размер файла {filename} превышает 25 МБ.",
            )
        total_size += size
        if total_size > MAX_TOTAL_SIZE:
            raise HTTPException(
                status_code=413,
                detail="Общий размер файлов превышает 100 МБ.",
            )

        try:
            with Image.open(upload.file) as image:
                if image.width * image.height > 50_000_000:
                    raise HTTPException(
                        status_code=400,
                        detail=f"Изображение {filename} имеет слишком большое разрешение.",
                    )
                image.verify()
        except (
            UnidentifiedImageError,
            OSError,
            ValueError,
            Image.DecompressionBombError,
        ) as exc:
            raise HTTPException(
                status_code=400,
                detail=f"Файл {filename} не является корректным изображением.",
            ) from exc
        finally:
            upload.file.seek(0)

        safe_name = re.sub(
            r"[^A-Za-z0-9._-]+",
            "_",
            PureWindowsPath(filename).name,
        ).strip("._")
        if not safe_name:
            safe_name = f"image{extension}"
        validated.append((upload, safe_name[:100], size))

    return validated


def _update_job(
    job_id: str,
    *,
    status: str,
    task_id: str | None = None,
    error: str | None = None,
) -> None:
    with _database_connection() as connection:
        connection.execute(
            """
            UPDATE jobs
            SET status = ?, task_id = COALESCE(?, task_id), error = ?
            WHERE id = ?
            """,
            (status, task_id, error, job_id),
        )


@app.post("/api/tasks", status_code=202)
async def create_task(files: Annotated[list[UploadFile], File()]):
    uploads = _validated_uploads(files)
    job_id = str(uuid.uuid4())
    input_prefix = f"jobs/{job_id}/input"
    output_prefix = f"jobs/{job_id}/output"

    with _database_connection() as connection:
        connection.execute(
            "INSERT INTO jobs (id, status, created_at) VALUES (?, ?, ?)",
            (job_id, "Submitting", datetime.now(timezone.utc).isoformat()),
        )

    try:
        s3 = s3_client()
        for index, (upload, filename, _size) in enumerate(uploads, start=1):
            key = f"{input_prefix}/{index:03d}_{filename}"
            upload.file.seek(0)
            content_type = mimetypes.guess_type(filename)[0]
            extra_args = {"ContentType": content_type} if content_type else {}
            s3.upload_fileobj(
                upload.file,
                S3_BUCKET,
                key,
                ExtraArgs=extra_args,
            )

        async with AsyncClient(timeout=BENTOML_TIMEOUT) as client:
            response = await client.post(
                f"{BENTOML_URL}/process/submit",
                json={
                    "job_id": job_id,
                    "bucket": S3_BUCKET,
                    "input_prefix": f"{input_prefix}/",
                    "output_prefix": output_prefix,
                    "model_path": MODEL_PATH,
                },
            )
            response.raise_for_status()
            task_id = response.json()["task_id"]
    except Exception as exc:
        logger.exception("Could not upload images or submit BentoML task for %s", job_id)
        _update_job(job_id, status="Failed", error="Не удалось отправить задачу на обработку.")
        raise HTTPException(
            status_code=503,
            detail="Не удалось сохранить изображения или запустить обработку.",
        ) from exc

    _update_job(job_id, status="Submitted", task_id=task_id)
    return {
        "job_id": job_id,
        "task_id": task_id,
        "status": "Submitted",
    }


def _get_job(job_id: str) -> sqlite3.Row:
    try:
        parsed_id = str(UUID(job_id))
    except ValueError as exc:
        raise HTTPException(status_code=404, detail="Задача не найдена.") from exc

    with _database_connection() as connection:
        job = connection.execute(
            "SELECT id, task_id, status, error, created_at FROM jobs WHERE id = ?",
            (parsed_id,),
        ).fetchone()
    if job is None:
        raise HTTPException(status_code=404, detail="Задача не найдена.")
    return job


def _load_report(job_id: str) -> dict:
    key = f"jobs/{job_id}/output/report.json"
    try:
        response = s3_client().get_object(Bucket=S3_BUCKET, Key=key)
        return json.loads(response["Body"].read())
    except Exception as exc:
        logger.exception("Could not load result report for job %s", job_id)
        raise HTTPException(
            status_code=502,
            detail="Обработка завершилась, но отчёт пока недоступен.",
        ) from exc


@app.get("/api/tasks/{job_id}")
async def get_task_status(job_id: str):
    job = _get_job(job_id)
    if not job["task_id"]:
        return {
            "job_id": job["id"],
            "status": job["status"],
            "error": job["error"],
            "created_at": job["created_at"],
        }

    try:
        async with AsyncClient(timeout=BENTOML_TIMEOUT) as client:
            response = await client.get(
                f"{BENTOML_URL}/process/status",
                params={"task_id": job["task_id"]},
            )
            response.raise_for_status()
            task = response.json()
    except (HTTPError, KeyError, ValueError) as exc:
        logger.exception("Could not read BentoML task status for job %s", job_id)
        raise HTTPException(
            status_code=502,
            detail="Не удалось получить состояние обработки.",
        ) from exc

    status = {
        "pending": "Pending",
        "in_progress": "Running",
        "completed": "Completed",
        "failed": "Failed",
        "canceled": "Cancelled",
    }.get(task["status"], task["status"])
    response = {
        "job_id": job["id"],
        "task_id": job["task_id"],
        "status": status,
        "created_at": job["created_at"],
    }
    if status == "Failed":
        response["error"] = "Обработка завершилась с ошибкой."
    elif status == "Completed":
        report = _load_report(job["id"])
        for result in report.get("results", []):
            for kind, key in result.get("artifacts", {}).items():
                result["artifacts"][kind] = (
                    f"/api/tasks/{job['id']}/artifacts/{Path(key).name}"
                )
        response["results"] = report
    return response


@app.get("/api/tasks/{job_id}/artifacts/{filename}")
def get_task_artifact(job_id: str, filename: str):
    _get_job(job_id)
    if Path(filename).name != filename:
        raise HTTPException(status_code=404, detail="Файл не найден.")

    key = f"jobs/{job_id}/output/{filename}"
    try:
        artifact = s3_client().get_object(Bucket=S3_BUCKET, Key=key)
    except Exception as exc:
        logger.exception("Could not load artifact %s for job %s", filename, job_id)
        raise HTTPException(status_code=404, detail="Файл не найден.") from exc

    body = artifact["Body"].read()
    artifact["Body"].close()
    content_type = artifact.get("ContentType") or "application/octet-stream"
    return Response(content=body, media_type=content_type)
