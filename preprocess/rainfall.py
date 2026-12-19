"""Rainfall CSV validation, gap/NaN handling, and spatial/temporal inspection."""

from __future__ import annotations

from pathlib import Path
import numpy as np
import pandas as pd


REQUIRED_COLS = {"station", "time_min", "mm_per_h"}


def validate_and_clean_rainfall(csv_path: str | Path, out_path: str | Path | None = None) -> pd.DataFrame:
    """Validate rainfall CSV schema, clip negative values, and interpolate missing/NaN gaps."""
    df = pd.read_csv(csv_path)
    missing = REQUIRED_COLS - set(df.columns)
    if missing:
        raise ValueError(f"Rainfall CSV missing required columns: {sorted(missing)}")

    if not ({"x", "y"}.issubset(df.columns) or {"lon", "lat"}.issubset(df.columns)):
        raise ValueError("Rainfall CSV must contain either (x, y) or (lon, lat) columns")

    df = df.sort_values(["station", "time_min"]).reset_index(drop=True)
    df["mm_per_h"] = pd.to_numeric(df["mm_per_h"], errors="coerce")
    df.loc[df["mm_per_h"] < 0, "mm_per_h"] = np.nan

    # Interpolate gaps per station in time, then ffill/bfill edges
    df["mm_per_h"] = (
        df.groupby("station")["mm_per_h"]
        .transform(lambda s: s.interpolate(method="linear").ffill().bfill().fillna(0.0))
    )

    if out_path is not None:
        df.to_csv(out_path, index=False)
    return df
