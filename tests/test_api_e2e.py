"""End-to-end tests for FastAPI backend and MPI cross-backend equivalence."""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import time
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from backend.api import create_app
from preprocess.synth_data import generate_synthetic_basin


def _find_solver() -> Path | None:
    for cand in [Path("build/floodwatch_solver.exe"), Path("build/floodwatch_solver")]:
        if cand.exists():
            return cand
    return None


@pytest.mark.skipif(_find_solver() is None, reason="C++ solver binary not built")
def test_serial_vs_mpi_equivalence(tmp_path: Path):
    solver = _find_solver()
    mpiexec = shutil.which("mpiexec") or shutil.which("mpirun")
    if not mpiexec:
        pytest.skip("mpiexec not available")

    data_dir = tmp_path / "data"
    generate_synthetic_basin(data_dir, nx=60, ny=60, dx=90.0, seed=42)

    env = os.environ.copy()
    env["PATH"] = r"C:\msys64\ucrt64\bin;C:\Program Files\Microsoft MPI\Bin;" + env.get("PATH", "")

    def run_backend(backend: str, ranks: int, jdir: Path) -> dict:
        cmd = [
            str(solver),
            "--backend", backend,
            "--job-dir", str(jdir),
            "--dem-bin", str(data_dir / "dem.bin"),
            "--dem-meta", str(data_dir / "dem_meta.json"),
            "--rainfall", str(data_dir / "rainfall.csv"),
            "--villages", str(data_dir / "villages.csv"),
            "--horizon", "1800",
        ]
        if ranks > 1:
            mpi_prefix = [mpiexec]
            if os.name != "nt":
                mpi_prefix.append("--oversubscribe")
            cmd = mpi_prefix + ["-n", str(ranks)] + cmd
        res = subprocess.run(cmd, env=env, capture_output=True, text=True)
        assert res.returncode == 0, res.stderr
        return json.loads((jdir / "meta.json").read_text(encoding="utf-8"))

    m_serial = run_backend("serial", 1, tmp_path / "job_serial")
    m_mpi2 = run_backend("mpi", 2, tmp_path / "job_mpi2")
    m_mpi4 = run_backend("mpi", 4, tmp_path / "job_mpi4")

    assert m_serial["dmax_hash"] == m_mpi2["dmax_hash"]
    assert m_serial["dmax_hash"] == m_mpi4["dmax_hash"]
    assert m_serial["steps"] == m_mpi4["steps"]


@pytest.mark.skipif(_find_solver() is None, reason="C++ solver binary not built")
def test_prime_grid_mpi_equivalence(tmp_path: Path):
    """Non-divisible prime grid (61x73) with prime rank counts (3, 5) catches split off-by-one bugs."""
    solver = _find_solver()
    mpiexec = shutil.which("mpiexec") or shutil.which("mpirun")
    if not mpiexec:
        pytest.skip("mpiexec not available")

    data_dir = tmp_path / "data"
    generate_synthetic_basin(data_dir, nx=61, ny=73, dx=90.0, seed=42)

    env = os.environ.copy()
    env["PATH"] = r"C:\msys64\ucrt64\bin;C:\Program Files\Microsoft MPI\Bin;" + env.get("PATH", "")

    def run_ranks(ranks: int, jdir: Path) -> dict:
        cmd = [
            str(solver),
            "--backend", "serial" if ranks == 1 else "mpi",
            "--job-dir", str(jdir),
            "--dem-bin", str(data_dir / "dem.bin"),
            "--dem-meta", str(data_dir / "dem_meta.json"),
            "--rainfall", str(data_dir / "rainfall.csv"),
            "--villages", str(data_dir / "villages.csv"),
            "--horizon", "600",
        ]
        if ranks > 1:
            mpi_prefix = [mpiexec]
            if os.name != "nt":
                mpi_prefix.append("--oversubscribe")
            cmd = mpi_prefix + ["-n", str(ranks)] + cmd
        res = subprocess.run(cmd, env=env, capture_output=True, text=True)
        assert res.returncode == 0, res.stderr
        return json.loads((jdir / "meta.json").read_text(encoding="utf-8"))

    m1 = run_ranks(1, tmp_path / "p_r1")
    m3 = run_ranks(3, tmp_path / "p_r3")
    m5 = run_ranks(5, tmp_path / "p_r5")

    assert m1["dmax_hash"] == m3["dmax_hash"]
    assert m1["dmax_hash"] == m5["dmax_hash"]
    assert m1["steps"] == m5["steps"]


@pytest.mark.skipif(_find_solver() is None, reason="C++ solver binary not built")
def test_fastapi_end_to_end():
    app = create_app("config.yaml")
    client = TestClient(app)

    resp = client.post(
        "/api/forecasts",
        json={"backend": "serial", "ranks": 1, "threads": 1, "grid_scale": 0.35},
    )
    assert resp.status_code == 200
    job_id = resp.json()["job_id"]

    status = None
    for _ in range(120):
        r = client.get(f"/api/forecasts/{job_id}")
        assert r.status_code == 200
        status = r.json()
        if status["state"] in ("done", "failed"):
            break
        time.sleep(0.25)

    assert status is not None
    assert status["state"] == "done", status
    assert status["timings"]["compute"] >= 0.0

    vresp = client.get(f"/api/forecasts/{job_id}/villages")
    assert vresp.status_code == 200
    villages = vresp.json()
    assert len(villages) == 10

    assert client.get(f"/files/{job_id}/max_depth.png").status_code == 200
    assert client.get(f"/files/{job_id}/bounds.json").status_code == 200
    assert client.get(f"/files/{job_id}/villages.csv").status_code == 200
