"""Aggregate FloodWatch meta.json benchmark runs and plot scaling charts."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def collect_and_plot(work_dir: Path, out_json: Path) -> None:
    runs = []
    for meta_file in sorted(work_dir.glob("*/meta.json")):
        m = json.loads(meta_file.read_text(encoding="utf-8"))
        runs.append({
            "name": meta_file.parent.name,
            "backend": m["backend"],
            "ranks": m["ranks"],
            "threads": m["threads"],
            "grid": f"{m['nx']}x{m['ny']}",
            "nx": m["nx"],
            "ny": m["ny"],
            "runtime_s": m["runtime_s"],
            "timings": m["timings"],
            "steps": m["steps"],
        })

    if not runs:
        print("No meta.json files found in", work_dir)
        return

    # Find serial baseline on largest grid for speedup calculation
    serial_runs = [r for r in runs if r["name"] == "serial"]
    t_base = serial_runs[0]["runtime_s"] if serial_runs else runs[0]["runtime_s"]

    for r in runs:
        workers = max(1, r["ranks"] * r["threads"])
        r["speedup"] = t_base / max(r["runtime_s"], 1e-9)
        r["efficiency"] = r["speedup"] / workers

    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps({"runs": runs, "baseline_s": t_base}, indent=2), encoding="utf-8")

    # Plot strong scaling if MPI runs exist
    strong = [r for r in runs if r["name"] == "serial" or r["name"].startswith("mpi_r")]
    if len(strong) >= 2:
        strong.sort(key=lambda x: x["ranks"])
        ranks = [r["ranks"] for r in strong]
        speedups = [r["speedup"] for r in strong]
        times = [r["runtime_s"] for r in strong]

        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10, 4))
        ax1.plot(ranks, speedups, "o-", label="Measured")
        ax1.plot(ranks, ranks, "--", color="gray", label="Ideal")
        ax1.set_xlabel("MPI Ranks")
        ax1.set_ylabel("Speedup")
        ax1.set_title("Strong Scaling Speedup")
        ax1.legend()
        ax1.grid(True, alpha=0.3)

        ax2.bar([str(r) for r in ranks], times, color="#3b82f6")
        ax2.axhline(300.0, color="red", linestyle="--", label="300 s Budget")
        ax2.set_xlabel("MPI Ranks")
        ax2.set_ylabel("Runtime (s)")
        ax2.set_title("Wall-Clock Runtime vs 300 s Gate")
        ax2.legend()
        ax2.grid(True, alpha=0.3)

        fig.tight_layout()
        fig.savefig(out_json.parent / "scaling_chart.png", dpi=150)
        plt.close(fig)

    print(f"Wrote {len(runs)} benchmark records to {out_json}")


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--work", default="bench/tmp_runs")
    p.add_argument("--out", default="bench/latest_benchmarks.json")
    args = p.parse_args()
    collect_and_plot(Path(args.work), Path(args.out))


if __name__ == "__main__":
    main()
