"""SRTM DEM pre-processing: void fill, UTM reprojection, metric resampling, and binary export."""

from __future__ import annotations

import json
from pathlib import Path
import numpy as np
from scipy import ndimage


def load_and_preprocess_dem(
    tif_path: str | Path,
    out_dir: str | Path,
    target_res: float = 90.0,
) -> dict:
    """Read SRTM GeoTIFF, fill -32768 voids, reproject to UTM metres, and write dem.bin + dem_meta.json."""
    try:
        import rasterio
        from rasterio.warp import Resampling, calculate_default_transform, reproject, transform_bounds
    except ImportError as exc:
        raise RuntimeError(
            "rasterio is required to preprocess GeoTIFF files; use preprocess.synth_data for synthetic DEMs"
        ) from exc

    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)

    with rasterio.open(tif_path) as src:
        lon_min, lat_min, lon_max, lat_max = transform_bounds(src.crs, "EPSG:4326", *src.bounds)
        lon_c = 0.5 * (lon_min + lon_max)
        lat_c = 0.5 * (lat_min + lat_max)
        zone = int((lon_c + 180.0) / 6.0) + 1
        epsg = (32600 if lat_c >= 0.0 else 32700) + zone
        utm = f"EPSG:{epsg}"
        tf, w, h = calculate_default_transform(
            src.crs, utm, src.width, src.height, *src.bounds, resolution=target_res
        )
        z = np.full((h, w), np.nan, dtype=np.float32)
        reproject(
            rasterio.band(src, 1),
            z,
            src_transform=src.transform,
            src_crs=src.crs,
            dst_transform=tf,
            dst_crs=utm,
            resampling=Resampling.average,
            src_nodata=-32768,
            dst_nodata=np.nan,
        )
        west, south, east, north = transform_bounds(utm, "EPSG:4326", *rasterio.transform.array_bounds(h, w, tf))

    void = np.isnan(z)
    if void.any():
        idx = ndimage.distance_transform_edt(void, return_distances=False, return_indices=True)
        z = z[tuple(idx)]

    z.astype(np.float32).tofile(out / "dem.bin")
    meta = {
        "nx": int(w),
        "ny": int(h),
        "dx": float(target_res),
        "origin_x": float(tf.c),
        "origin_y": float(tf.f),
        "south": float(south),
        "west": float(west),
        "north": float(north),
        "east": float(east),
        "bounds": [[float(south), float(west)], [float(north), float(east)]],
        "crs": str(utm),
        "dtype": "float32",
    }
    (out / "dem_meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    return meta


def lonlat_to_rc(lon: np.ndarray, lat: np.ndarray, meta: dict) -> tuple[np.ndarray, np.ndarray]:
    """Map WGS84 lon/lat arrays to grid (row, col) using DEM metadata."""
    west = float(meta["west"])
    east = float(meta["east"])
    south = float(meta["south"])
    north = float(meta["north"])
    nx = int(meta["nx"])
    ny = int(meta["ny"])
    col = np.clip(((lon - west) / max(east - west, 1e-12) * nx).astype(int), 0, nx - 1)
    row = np.clip(((north - lat) / max(north - south, 1e-12) * ny).astype(int), 0, ny - 1)
    return row, col
