ё## Local Prefect worker

Prefect server runs on the host. Start the worker in a separate terminal:

```powershell
.\start-prefect-worker.ps1
```

The worker uses the host-side Prefect API and RustFS endpoint. Keep this
terminal running while processing tasks.