$ErrorActionPreference = "Stop"

$env:PREFECT_API_URL = "http://127.0.0.1:4200/api"
$env:S3_ENDPOINT_URL = "http://127.0.0.1:9100"
$env:S3_ACCESS_KEY = $env:S3_ACCESS_KEY ?? "parts-app"
$env:S3_SECRET_KEY = $env:S3_SECRET_KEY ?? "parts-app-local-password"
$env:S3_REGION = $env:S3_REGION ?? "us-east-1"

& .\.venv\Scripts\python.exe -m prefect worker start `
    --pool parts-detector `
    --type process `
    --install-policy never
