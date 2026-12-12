# Docker services

The Compose file starts the web application, RustFS object storage, and the
GPU-enabled BentoML parts detector service. From the repository root:

```powershell
# Optionally set S3_ACCESS_KEY, S3_SECRET_KEY and WEIGHTS_DIR in a local .env file.
docker compose up --build -d

docker compose logs -f webapp parts-detector
docker compose down
```

The BentoML service image uses the CUDA 12.8 PyTorch runtime; Docker must have GPU support
and a compatible NVIDIA driver available. The default model mount is
`./weights:/models:ro`; `WEIGHTS_DIR` can override the host directory. The
application, BentoML task state, and object storage use named Docker volumes.
Ports are bound to localhost: web `8000` and RustFS `9100` / `9101`.
