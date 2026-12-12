from __future__ import annotations

import asyncio
import os
import subprocess
import sys
from pathlib import Path

from prefect.client.orchestration import get_client
from prefect.client.schemas.actions import WorkPoolCreate
from prefect.exceptions import ObjectNotFound


async def ensure_worker_pool() -> None:
    async with get_client() as client:
        try:
            await client.read_work_pool("parts-detector")
        except ObjectNotFound:
            await client.create_work_pool(
                WorkPoolCreate(name="parts-detector", type="process")
            )


asyncio.run(ensure_worker_pool())
subprocess.run(["prefect", "deploy", "--no-prompt"], cwd="/app", check=True)
os.execvp(
    "prefect",
    [
        "prefect",
        "worker",
        "start",
        "--pool",
        "parts-detector",
        "--type",
        "process",
        "--install-policy",
        "never",
    ],
)
