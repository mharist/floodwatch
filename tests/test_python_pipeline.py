"""Python integration tests for preprocessing, postprocessing, and FastAPI backend."""

from __future__ import annotations

import json
from pathlib import Path
import numpy as np
import pandas as pd
import pytest

from preprocess.synth_data import generate_synthetic_basin
from preprocess.rainfall import validate_and_clean_rainfall
from postprocess.png_render import render_job_outputs
from postprocess.village_risk import villages_to_geojson, villages_to_csv_string


def test_synth_data_and_rainfall_cleaning(tmp_path: Path):
    meta = generate_synthetic_basin(tmp_path, nx=40, ny=40, dx=90.0, seed=42)
    assert meta["nx"] == 40
    assert (tmp_path / "dem.bin").exists()
    assert (tmp_path / "rainfall.csv").exists()
    assert (tmp_path / "villages.csv").exists()

    # Inject a NaN gap and verify cleaning
    df = pd.read_csv(tmp_path / "rainfall.csv")
    df.loc[2, "mm_per_h"] = np.nan
    dirty = tmp_path / "dirty_rain.csv"
    df.to_csv(dirty, index=False)
    cleaned = validate_and_clean_rainfall(dirty)
    assert not cleaned["mm_per_h"].isna().any()


def test_png_render_and_village_export(tmp_path: Path):
    meta = generate_synthetic_basin(tmp_path / "data", nx=20, ny=20, dx=90.0)
    jdir = tmp_path / "job"
    jdir.mkdir()
    np.full((20, 20), 1.5, dtype=np.float32).tofile(jdir / "depth_h01.bin")
    np.full((20, 20), 2.1, dtype=np.float32).tofile(jdir / "max_depth.bin")
    np.full((20, 20), 45.0, dtype=np.float32).tofile(jdir / "arrival.bin")

    res = render_job_outputs(jdir, tmp_path / "data" / "dem_meta.json")
    assert "max_depth.png" in res["rendered"]
    assert (jdir / "bounds.json").exists()
    assert (jdir / "depth_h01.png").exists()

    villages = [{
        "name": "TestVillage",
        "lon": 73.0,
        "lat": 33.7,
        "population": 1200,
        "max_depth_m": 2.1,
        "hazard": 1.4,
        "arrival_min": 45.0,
        "level": "SEVERE",
    }]
    gj = villages_to_geojson(villages)
    assert gj["features"][0]["properties"]["level"] == "SEVERE"
    csv_str = villages_to_csv_string(villages)
    assert "TestVillage,SEVERE,1200" in csv_str
