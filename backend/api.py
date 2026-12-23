"""FastAPI backend for FloodWatch."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Literal

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from backend.jobs import ForecastRequest, JobManager


class ForecastCreateBody(BaseModel):
    backend: Literal["serial", "openmp", "mpi", "hybrid", "cuda", "mpicuda"] = Field(default="serial")
    ranks: int = Field(default=1, ge=1, le=64)
    threads: int = Field(default=1, ge=1, le=64)
    gpus: int = Field(default=1, ge=1, le=16)
    grid_scale: float = Field(default=1.0, ge=0.25, le=5.0)
    cuda_aware_mpi: bool = Field(default=False)


def create_app(config_path: str = "config.yaml") -> FastAPI:
    app = FastAPI(title="FloodWatch", version="2.0.0")
    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_methods=["*"],
        allow_headers=["*"],
    )

    manager = JobManager(config_path=config_path)

    @app.post("/api/forecasts")
    def start_forecast(body: ForecastCreateBody) -> dict[str, str]:
        job_id = manager.submit(
            ForecastRequest(
                backend=body.backend,
                ranks=body.ranks,
                threads=body.threads,
                gpus=body.gpus,
                grid_scale=body.grid_scale,
                cuda_aware_mpi=body.cuda_aware_mpi,
            )
        )
        return {"job_id": job_id}

    @app.get("/api/forecasts/{job_id}")
    def get_forecast_status(job_id: str) -> dict[str, Any]:
        status = manager.get_status(job_id)
        if status is None:
            raise HTTPException(status_code=404, detail="Job not found")
        return status

    @app.get("/api/forecasts/{job_id}/villages")
    def get_forecast_villages(job_id: str) -> list[dict[str, Any]]:
        villages = manager.get_villages(job_id)
        if villages is None:
            raise HTTPException(status_code=404, detail="Villages result not ready")
        return villages

    @app.get("/api/benchmarks")
    def get_benchmarks() -> dict[str, Any]:
        bench_file = Path("bench/latest_benchmarks.json")
        if not bench_file.exists():
            return {"available": False, "runs": []}
        return {"available": True, **json.loads(bench_file.read_text(encoding="utf-8"))}

    app.mount("/files", StaticFiles(directory=str(manager.results_dir)), name="files")
    if Path("frontend").is_dir():
        app.mount("/", StaticFiles(directory="frontend", html=True), name="ui")

    return app


app = create_app()
