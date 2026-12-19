"""GeoJSON and CSV export helpers for FloodWatch village risk results."""

from __future__ import annotations

import csv
import io
import json
from pathlib import Path


def villages_to_geojson(villages: list[dict]) -> dict:
    features = []
    for v in villages:
        features.append({
            "type": "Feature",
            "geometry": {"type": "Point", "coordinates": [v["lon"], v["lat"]]},
            "properties": {
                "name": v["name"],
                "population": v["population"],
                "max_depth_m": v["max_depth_m"],
                "hazard": v["hazard"],
                "arrival_min": v["arrival_min"],
                "level": v["level"],
            },
        })
    return {"type": "FeatureCollection", "features": features}


def villages_to_csv_string(villages: list[dict]) -> str:
    buf = io.StringIO()
    writer = csv.writer(buf)
    writer.writerow(["name", "level", "population", "max_depth_m", "hazard", "arrival_min", "lon", "lat"])
    for v in villages:
        writer.writerow([
            v["name"],
            v["level"],
            v["population"],
            v["max_depth_m"],
            v["hazard"],
            "" if v["arrival_min"] is None else round(v["arrival_min"], 1),
            v["lon"],
            v["lat"],
        ])
    return buf.getvalue()


def export_village_artifacts(job_dir: str | Path) -> None:
    jdir = Path(job_dir)
    vpath = jdir / "villages.json"
    if not vpath.exists():
        return
    villages = json.loads(vpath.read_text(encoding="utf-8"))
    (jdir / "villages.geojson").write_text(
        json.dumps(villages_to_geojson(villages), indent=2), encoding="utf-8"
    )
    (jdir / "villages.csv").write_text(villages_to_csv_string(villages), encoding="utf-8")
