"""Synthetic basin generator for FloodWatch.

Generates a Gaussian-hill valley with a meandering river channel, 5 rain gauge
stations, 10 villages placed at varying elevations along the valley/floodplain,
and an optional upstream inflow hydrograph. Outputs dem.bin, dem_meta.json,
rainfall.csv, villages.csv, and inflow.csv so the entire system runs without
external SRTM data.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import os
from pathlib import Path
import numpy as np


def generate_synthetic_basin(
    out_dir: str | Path,
    nx: int = 200,
    ny: int = 200,
    dx: float = 90.0,
    seed: int = 42,
) -> dict:
    rng = np.random.default_rng(seed)
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)

    # Metric coordinates (origin at UTM zone 43N roughly near Islamabad/Rawalpindi)
    origin_x = 300000.0
    origin_y = 3720000.0
    lon0, lat0 = 72.8, 33.6
    deg_per_m_lon = 1.0 / 92500.0
    deg_per_m_lat = 1.0 / 111000.0

    yy, xx = np.mgrid[0:ny, 0:nx].astype(np.float64)
    x_norm = xx / max(nx - 1, 1)
    y_norm = yy / max(ny - 1, 1)

    # Valley slopes down from north-west (y=0) to south-east (y=ny-1)
    valley_slope = 35.0 * (1.0 - y_norm) + 80.0 * np.abs(x_norm - 0.5) ** 1.6

    # Gaussian hills flanking the valley
    hill1 = 45.0 * np.exp(-(((x_norm - 0.2) / 0.15) ** 2 + ((y_norm - 0.35) / 0.2) ** 2))
    hill2 = 50.0 * np.exp(-(((x_norm - 0.82) / 0.14) ** 2 + ((y_norm - 0.55) / 0.22) ** 2))
    hill3 = 25.0 * np.exp(-(((x_norm - 0.3) / 0.18) ** 2 + ((y_norm - 0.78) / 0.15) ** 2))

    # Meandering river channel down the center
    channel_center = 0.5 + 0.08 * np.sin(2.0 * np.pi * y_norm)
    dist_chan = np.abs(x_norm - channel_center)
    channel = -8.0 * np.exp(-((dist_chan / 0.035) ** 2))

    # Subtle terrain roughness
    micro = 0.6 * rng.standard_normal((ny, nx))
    z = (100.0 + valley_slope + hill1 + hill2 + hill3 + channel + micro).astype(np.float32)

    dem_bin_path = out / "dem.bin"
    z.tofile(dem_bin_path)

    south = lat0 - (ny * dx) * deg_per_m_lat
    north = lat0
    west = lon0
    east = lon0 + (nx * dx) * deg_per_m_lon

    meta = {
        "nx": int(nx),
        "ny": int(ny),
        "dx": float(dx),
        "origin_x": origin_x,
        "origin_y": origin_y,
        "south": float(south),
        "west": float(west),
        "north": float(north),
        "east": float(east),
        "bounds": [[float(south), float(west)], [float(north), float(east)]],
        "crs": "EPSG:32643",
        "dtype": "float32",
        "seed": int(seed),
    }
    meta_path = out / "dem_meta.json"
    meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")

    # 5 rain stations across the basin (in grid metres x, y)
    stations = [
        ("ST_NW", 0.20 * nx * dx, 0.20 * ny * dx, 1.35),
        ("ST_NE", 0.80 * nx * dx, 0.22 * ny * dx, 1.15),
        ("ST_CTR", 0.50 * nx * dx, 0.48 * ny * dx, 1.50),
        ("ST_SW", 0.22 * nx * dx, 0.80 * ny * dx, 0.90),
        ("ST_SE", 0.78 * nx * dx, 0.82 * ny * dx, 1.00),
    ]
    rain_times_min = [0, 30, 60, 120, 180, 240, 300, 360]
    rain_profile = [15.0, 45.0, 95.0, 120.0, 85.0, 40.0, 18.0, 5.0]

    rain_csv_path = out / "rainfall.csv"
    with open(rain_csv_path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["station", "x", "y", "time_min", "mm_per_h"])
        for st_name, sx, sy, mult in stations:
            for tm, base_mm in zip(rain_times_min, rain_profile):
                w.writerow([st_name, round(origin_x + sx, 2), round(origin_y + sy, 2), tm, round(base_mm * mult, 2)])

    # 10 villages: some inside the river valley, some on higher terraces
    village_specs = [
        ("Kotli_Channel", 0.50, 0.25, 4200),
        ("Nala_Crossing", 0.53, 0.42, 6800),
        ("Sohan_Bend", 0.46, 0.58, 9500),
        ("Shahpur_Low", 0.51, 0.75, 5100),
        ("Rivergate", 0.48, 0.90, 11200),
        ("Chak_Terrace", 0.36, 0.35, 3100),
        ("Margalla_East", 0.65, 0.48, 2700),
        ("Rawat_Plain", 0.60, 0.70, 4400),
        ("Kallar_Ridge", 0.22, 0.34, 1800),
        ("Bani_Highland", 0.80, 0.54, 1500),
    ]
    villages_csv_path = out / "villages.csv"
    with open(villages_csv_path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["name", "lon", "lat", "population", "row", "col"])
        for name, xf, yf, pop in village_specs:
            col = int(np.clip(round(xf * (nx - 1)), 0, nx - 1))
            row = int(np.clip(round(yf * (ny - 1)), 0, ny - 1))
            lon = west + (col + 0.5) * dx * deg_per_m_lon
            lat = north - (row + 0.5) * dx * deg_per_m_lat
            w.writerow([name, round(lon, 6), round(lat, 6), pop, row, col])

    # Optional upstream inflow hydrograph at the top of the river channel
    inflow_csv_path = out / "inflow.csv"
    with open(inflow_csv_path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["time_min", "discharge_m3s"])
        for tm, q in [(0, 40.0), (60, 180.0), (120, 420.0), (180, 350.0), (240, 180.0), (360, 60.0)]:
            w.writerow([tm, q])

    return meta


def main() -> None:
    p = argparse.ArgumentParser(description="Generate synthetic FloodWatch dataset")
    p.add_argument("--out", default="data", help="Output directory")
    p.add_argument("--nx", type=int, default=200)
    p.add_argument("--ny", type=int, default=200)
    p.add_argument("--dx", type=float, default=90.0)
    p.add_argument("--seed", type=int, default=42)
    args = p.parse_args()
    meta = generate_synthetic_basin(args.out, args.nx, args.ny, args.dx, args.seed)
    print(f"Generated synthetic basin {meta['nx']}x{meta['ny']} (dx={meta['dx']} m) in {args.out}")


if __name__ == "__main__":
    main()
