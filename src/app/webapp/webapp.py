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
from PIL import Image, UnidentifiedImageError
from prefect.client.orchestration import get_client
from prefect.deployments import run_deployment
from starlette.requests import Request

from app.common.storage import s3_client

logger = logging.getLogger(__name__)
WEB_ROOT = Path(__file__).resolve().parent
DATABASE_PATH = Path(os.getenv("APP_DATABASE_PATH", ".local/jobs.sqlite3"))
S3_BUCKET = os.getenv("S3_BUCKET", "parts")
MODEL_PATH = os.getenv("PARTS_MODEL_PATH", "weights/part_detector_best.pt")
PREFECT_DEPLOYMENT = os.getenv(
    "PREFECT_DEPLOYMENT",
    "Uploaded parts detector/uploaded-parts-detector",
)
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
                flow_run_id TEXT,
                status TEXT NOT NULL,
                error TEXT,
                created_at TEXT NOT NULL
            )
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
    flow_run_id: str | None = None,
    error: str | None = None,
) -> None:
    with _database_connection() as connection:
        connection.execute(
            """
            UPDATE jobs
            SET status = ?, flow_run_id = COALESCE(?, flow_run_id), error = ?
            WHERE id = ?
            """,
            (status, flow_run_id, error, job_id),
        )


@app.post("/api/tasks", status_code=202)
def create_task(files: Annotated[list[UploadFile], File()]):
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

        flow_run = run_deployment(
            name=PREFECT_DEPLOYMENT,
            parameters={
                "job_id": job_id,
                "bucket": S3_BUCKET,
                "input_prefix": f"{input_prefix}/",
                "output_prefix": output_prefix,
                "model_path": MODEL_PATH,
            },
            timeout=0,
            as_subflow=False,
            idempotency_key=job_id,
        )
    except Exception as exc:
        logger.exception("Could not upload images or submit Prefect flow for %s", job_id)
        _update_job(job_id, status="Failed", error="Не удалось отправить задачу на обработку.")
        raise HTTPException(
            status_code=503,
            detail="Не удалось сохранить изображения или запустить обработку.",
        ) from exc

    _update_job(job_id, status="Submitted", flow_run_id=str(flow_run.id))
    return {
        "job_id": job_id,
        "flow_run_id": str(flow_run.id),
        "status": "Submitted",
    }


def _get_job(job_id: str) -> sqlite3.Row:
    try:
        parsed_id = str(UUID(job_id))
    except ValueError as exc:
        raise HTTPException(status_code=404, detail="Задача не найдена.") from exc

    with _database_connection() as connection:
        job = connection.execute(
            "SELECT id, flow_run_id, status, error, created_at FROM jobs WHERE id = ?",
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
    if not job["flow_run_id"]:
        return {
            "job_id": job["id"],
            "status": job["status"],
            "error": job["error"],
            "created_at": job["created_at"],
        }

    async with get_client() as client:
        flow_run = await client.read_flow_run(UUID(job["flow_run_id"]))

    state = flow_run.state
    status = state.name if state else "Pending"
    response = {
        "job_id": job["id"],
        "flow_run_id": job["flow_run_id"],
        "status": status,
        "created_at": job["created_at"],
    }
    if status in {"Failed", "Crashed"}:
        response["error"] = state.message if state else "Обработка завершилась с ошибкой."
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
