FROM python:3.12-slim

ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    UV_PROJECT_ENVIRONMENT=/opt/venv \
    PATH="/opt/venv/bin:/root/.local/bin:$PATH"

COPY --from=ghcr.io/astral-sh/uv:latest /uv /uvx /bin/

WORKDIR /app
COPY docker/pyproject.toml docker/uv.lock /opt/runtime/
RUN uv sync --project /opt/runtime --frozen --no-dev --no-install-project \
    --no-cache

COPY src ./src

EXPOSE 8000
