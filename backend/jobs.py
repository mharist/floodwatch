"""Single-worker queued job runner for FloodWatch forecasts."""

from __future__ import annotations

import json
import os
import queue
import shutil
import subprocess
import threading
import time
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml

from preprocess.synth_data import generate_synthetic_basin
from postprocess.png_render import render_job_outputs
from postprocess.village_risk import export_village_artifacts


@dataclass
class ForecastRequest:
    backend: str = "serial"
    ranks: int = 1
    threads: int = 1
    gpus: int = 1
    grid_scale: float = 1.0
    cuda_aware_mpi: bool = False


class JobManager:
    def __init__(self, config_path: str | Path = "config.yaml") -> None:
        self.root = Path.cwd()
        self.config = yaml.safe_load(Path(config_path).read_text(encoding="utf-8"))
        self.results_dir = self.root / self.config["paths"]["results_dir"]
        self.results_dir.mkdir(parents=True, exist_ok=True)
        self.state_file = self.results_dir / "jobs_index.json"

        self._lock = threading.Lock()
        self._queue: queue.Queue[tuple[str, ForecastRequest]] = queue.Queue()
        self._jobs: dict[str, dict[str, Any]] = self._load_persisted_jobs()

        self._worker = threading.Thread(target=self._worker_loop, daemon=True)
        self._worker.start()

    def _load_persisted_jobs(self) -> dict[str, dict[str, Any]]:
        if self.state_file.exists():
            try:
                data = json.loads(self.state_file.read_text(encoding="utf-8"))
                # Any job that was running when the server stopped is marked failed
                for j in data.values():
                    if j.get("state") in ("queued", "running"):
                        j["state"] = "failed"
                        j["error"] = "Interrupted by server restart"
                return data
            except Exception:
                return {}
        return {}

    def _persist(self) -> None:
        self.state_file.write_text(json.dumps(self._jobs, indent=2), encoding="utf-8")

    def submit(self, req: ForecastRequest) -> str:
        job_id = uuid.uuid4().hex[:8]
        jdir = self.results_dir / job_id
        jdir.mkdir(parents=True, exist_ok=True)
        with self._lock:
            self._jobs[job_id] = {
                "job_id": job_id,
                "state": "queued",
                "progress": 0.0,
                "request": {
                    "backend": req.backend,
                    "ranks": req.ranks,
                    "threads": req.threads,
                    "gpus": req.gpus,
                    "grid_scale": req.grid_scale,
                },
                "created_at": time.time(),
            }
            self._persist()
        self._queue.put((job_id, req))
        return job_id

    def get_status(self, job_id: str) -> dict[str, Any] | None:
        with self._lock:
            job = self._jobs.get(job_id)
            if job is None:
                return None
            out = dict(job)

        jdir = self.results_dir / job_id
        if out["state"] == "running":
            pfile = jdir / "progress.json"
            if pfile.exists():
                try:
                    p = json.loads(pfile.read_text(encoding="utf-8"))
                    out["progress"] = p.get("progress", out.get("progress", 0.0))
                    out["wall_s"] = p.get("wall_s", 0.0)
                    out["steps"] = p.get("steps", 0)
                except Exception:
                    pass
        return out

    def get_villages(self, job_id: str) -> list[dict[str, Any]] | None:
        vfile = self.results_dir / job_id / "villages.json"
        if not vfile.exists():
            return None
        return json.loads(vfile.read_text(encoding="utf-8"))

    def _resolve_solver_bin(self) -> Path:
        env_bin = os.getenv("FW_SOLVER_BIN")
        if env_bin and Path(env_bin).exists():
            return Path(env_bin)
        cfg_bin = self.root / self.config["paths"]["solver_bin"]
        for cand in [cfg_bin, cfg_bin.with_suffix(".exe")]:
            if cand.exists():
                return cand
        raise FileNotFoundError("Could not locate compiled floodwatch_solver binary")

    def _worker_loop(self) -> None:
        while True:
            job_id, req = self._queue.get()
            try:
                self._run_job(job_id, req)
            except Exception as exc:
                with self._lock:
                    if job_id in self._jobs:
                        self._jobs[job_id]["state"] = "failed"
                        self._jobs[job_id]["error"] = str(exc)
                        self._persist()
            finally:
                self._queue.task_done()

    def _run_job(self, job_id: str, req: ForecastRequest) -> None:
        jdir = self.results_dir / job_id
        with self._lock:
            self._jobs[job_id]["state"] = "running"
            self._jobs[job_id]["started_at"] = time.time()
            self._persist()

        # Prepare dataset scaled by grid_scale (default base 200x200 so UI runs stay snappy)
        base_n = 200
        nx = max(40, int(round(base_n * req.grid_scale)))
        ny = max(40, int(round(base_n * req.grid_scale)))
        data_dir = jdir / "input"
        generate_synthetic_basin(
            data_dir,
            nx=nx,
            ny=ny,
            dx=float(self.config["grid"]["dx"]),
            seed=int(self.config["simulation"]["seed"]),
        )

        solver_bin = self._resolve_solver_bin()
        sim_cfg = self.config["simulation"]
        cmd = [
            str(solver_bin),
            "--backend", req.backend,
            "--job-dir", str(jdir),
            "--dem-bin", str(data_dir / "dem.bin"),
            "--dem-meta", str(data_dir / "dem_meta.json"),
            "--rainfall", str(data_dir / "rainfall.csv"),
            "--villages", str(data_dir / "villages.csv"),
            "--horizon", str(sim_cfg["horizon_s"]),
            "--cfl", str(sim_cfg["cfl"]),
            "--dt-max", str(sim_cfg["dt_max"]),
            "--manning", str(sim_cfg["manning_n"]),
            "--threads", str(req.threads),
            "--gpus", str(req.gpus),
        ]

        if req.backend in ("mpi", "hybrid", "mpicuda"):
            mpi_cmd = shutil.which("mpiexec") or shutil.which("mpirun")
            if not mpi_cmd:
                raise RuntimeError("MPI backend requested, but mpiexec/mpirun not found on PATH")
            cmd = [mpi_cmd, "-n", str(max(1, req.ranks))] + cmd

        env = os.environ.copy()
        env["OMP_NUM_THREADS"] = str(max(1, req.threads))
        # Ensure MSYS2 & MS-MPI runtime DLLs are discoverable on Windows
        extra_paths = [r"C:\msys64\ucrt64\bin", r"C:\Program Files\Microsoft MPI\Bin"]
        env["PATH"] = os.pathsep.join(extra_paths + [env.get("PATH", "")])

        log_path = jdir / "solver.log"
        with open(log_path, "w", encoding="utf-8") as logf:
            proc = subprocess.run(cmd, stdout=logf, stderr=subprocess.STDOUT, env=env)

        if proc.returncode != 0 or not (jdir / "DONE").exists():
            tail = log_path.read_text(encoding="utf-8")[-800:] if log_path.exists() else ""
            raise RuntimeError(f"Solver exited with code {proc.returncode}: {tail}")

        # Post-process binary snapshots into transparent PNGs and village exports
        render_job_outputs(jdir, data_dir / "dem_meta.json")
        export_village_artifacts(jdir)

        meta = json.loads((jdir / "meta.json").read_text(encoding="utf-8"))
        with self._lock:
            self._jobs[job_id]["state"] = "done"
            self._jobs[job_id]["progress"] = 1.0
            self._jobs[job_id]["runtime_s"] = meta.get("runtime_s")
            self._jobs[job_id]["timings"] = meta.get("timings")
            self._jobs[job_id]["steps"] = meta.get("steps")
            self._jobs[job_id]["mass_error_rel"] = meta.get("mass_error_rel")
            self._jobs[job_id]["dmax_hash"] = meta.get("dmax_hash")
            self._jobs[job_id]["grid"] = [meta.get("ny"), meta.get("nx")]
            self._persist()
