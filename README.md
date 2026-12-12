# Docker services

The Compose file starts the web application, RustFS object storage, Prefect server,
and the GPU-enabled Prefect process worker. From the repository root:

```powershell
# Optionally set S3_ACCESS_KEY, S3_SECRET_KEY and WEIGHTS_DIR in a local .env file.
docker compose up --build -d

docker compose logs -f webapp prefect-worker
docker compose down
```

The worker image uses the CUDA 12.8 PyTorch runtime; Docker must have GPU support
and a compatible NVIDIA driver available. The default model mount is
`./weights:/models:ro`; `WEIGHTS_DIR` can override the host directory. The
Prefect server and application state use named Docker volumes. Ports are bound
to localhost: web `8000`, Prefect `4200`, and RustFS `9100` / `9101`.
