"""Render FloodWatch binary outputs (depth_hNN.bin, max_depth.bin, arrival.bin) to transparent PNGs."""

from __future__ import annotations

import json
from pathlib import Path
import numpy as np
from PIL import Image


def depth_to_rgba(depth: np.ndarray, max_scale_m: float = 3.0) -> np.ndarray:
    """Transparent -> cyan/blue -> amber -> red depth ramp."""
    d = np.clip(depth / max_scale_m, 0.0, 1.0)
    rgba = np.zeros((*depth.shape, 4), dtype=np.uint8)
    rgba[..., 0] = (255.0 * np.clip(2.0 * d - 0.3, 0.0, 1.0)).astype(np.uint8)
    rgba[..., 1] = (180.0 * (1.0 - np.abs(2.0 * d - 0.8))).clip(0, 255).astype(np.uint8)
    rgba[..., 2] = (255.0 * np.clip(1.0 - 1.3 * d, 0.0, 1.0)).astype(np.uint8)
    rgba[..., 3] = np.where(depth > 0.05, (100.0 + 140.0 * d).clip(0, 240), 0).astype(np.uint8)
    return rgba


def arrival_to_rgba(arrival_min: np.ndarray, horizon_min: float = 360.0) -> np.ndarray:
    """Early arrival = bright red/orange, late arrival = cool purple/blue, never flooded = transparent."""
    valid = arrival_min >= 0.0
    t = np.where(valid, np.clip(arrival_min / max(horizon_min, 1.0), 0.0, 1.0), 0.0)
    rgba = np.zeros((*arrival_min.shape, 4), dtype=np.uint8)
    rgba[..., 0] = (255.0 * (1.0 - 0.7 * t)).astype(np.uint8)
    rgba[..., 1] = (140.0 * (1.0 - t)).astype(np.uint8)
    rgba[..., 2] = (60.0 + 195.0 * t).astype(np.uint8)
    rgba[..., 3] = np.where(valid, 195, 0).astype(np.uint8)
    return rgba


def render_job_outputs(job_dir: str | Path, dem_meta_path: str | Path) -> dict:
    """Convert all .bin snapshots in job_dir to .png and write bounds.json."""
    jdir = Path(job_dir)
    meta = json.loads(Path(dem_meta_path).read_text(encoding="utf-8"))
    nx, ny = int(meta["nx"]), int(meta["ny"])
    bounds = meta.get("bounds", [[meta["south"], meta["west"]], [meta["north"], meta["east"]]])

    (jdir / "bounds.json").write_text(json.dumps({"bounds": bounds, "nx": nx, "ny": ny}), encoding="utf-8")

    rendered = []
    for bin_path in sorted(jdir.glob("depth_h*.bin")):
        arr = np.fromfile(bin_path, dtype=np.float32).reshape((ny, nx))
        png_path = bin_path.with_suffix(".png")
        Image.fromarray(depth_to_rgba(arr)).save(png_path)
        rendered.append(png_path.name)

    max_bin = jdir / "max_depth.bin"
    if max_bin.exists():
        arr = np.fromfile(max_bin, dtype=np.float32).reshape((ny, nx))
        Image.fromarray(depth_to_rgba(arr)).save(jdir / "max_depth.png")
        rendered.append("max_depth.png")

    arr_bin = jdir / "arrival.bin"
    if arr_bin.exists():
        arr = np.fromfile(arr_bin, dtype=np.float32).reshape((ny, nx))
        Image.fromarray(arrival_to_rgba(arr)).save(jdir / "arrival.png")
        rendered.append("arrival.png")

    return {"bounds": bounds, "rendered": rendered}
