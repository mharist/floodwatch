# FloodWatch Performance & Validation Report

## 1. Architecture Summary
FloodWatch separates the **HPC hot path** (C++17 / OpenMP / MPI / CUDA in `solver/`) from **pre/post-processing and job orchestration** (Python in `preprocess/`, `postprocess/`, `backend/`) and a **lightweight web UI** (`frontend/`).

```
Leaflet + JS  ──REST/Poll──►  FastAPI (single-job queue)  ──mpirun/exec──►  C++17 / CUDA Solver
                                                                              ├─ rank 0: scatter, gather, PNG/JSON
                                                                              └─ ranks: 2D Cart + non-blocking halo + SWE
```

## 2. Measured Scaling Results (1000 × 1000 Grid, 6-Hour Horizon, `float64`, Windows Laptop)

All 1000×1000 runs executed **6,669 time steps** and produced the identical deterministic output hash `dmax_hash = 4c39a3f340f2cc13`.

### Strong Scaling (Fixed 1000 × 1000 Grid)

| Backend | Ranks | Compute (s) | Halo (s) | Reduce (s) | I/O (s) | Total (s) | Speedup | Efficiency | 300 s Gate |
|---------|------:|------------:|---------:|-----------:|--------:|----------:|--------:|-----------:|:----------:|
| `serial` | 1 | 1856.08 | 0.00 | 103.72 | 0.28 | **1976.41** | 1.00× | 100.0% | OVER |
| `mpi` | 2 | 988.92 | 15.65 | 70.24 | 0.46 | **1082.65** | 1.83× | 91.3% | OVER |
| `mpi` | 4 | 971.77 | 229.97 | 252.44 | 1.03 | **1460.37** | 1.35× | 33.8% | OVER |
| `mpi` | 8 | 643.48 | 439.98 | 727.88 | 1.50 | **1815.95** | 1.09× | 13.6% | OVER |

### Weak Scaling (~250,000 Cells per Rank)

| Ranks | Grid | Steps | Compute (s) | Halo (s) | Reduce (s) | Total (s) |
|------:|------|------:|------------:|---------:|-----------:|----------:|
| 1 | 500 × 500 | 8,782 | 637.46 | 0.76 | 37.11 | **679.93** |
| 2 | 707 × 707 | 9,528 | 853.99 | 18.48 | 60.55 | **939.36** |
| 4 | 1000 × 1000 | 6,669 | 984.16 | 220.54 | 272.69 | **1483.62** |

![Strong Scaling Chart](../bench/scaling_chart.png)

### Backends Verified on Google Colab (Tesla T4 GPU, CUDA 13.0, GCC 13.3.0, OpenMP 4.5, Open MPI 3.1)
- **Hardware**: NVIDIA Tesla T4 (15 GiB VRAM, `sm_75`), Intel Xeon @ 2.00 GHz (1 core / 2 threads), 12 GiB RAM.
- **CTest (full CUDA + OpenMP + MPI build)**: **3/3 PASSED in 0.35 s** (`lake_at_rest: 1.767e-14`, `dam_break_stoker: 1.04%`, `mass_conservation: 1.0652e-13`, `serial_vs_openmp: 0.000e+00`, `scatter_gather_linear_field: 0.000e+00`).
- **Pytest (Linux, Open MPI `--oversubscribe`)**: **5/5 PASSED in 6.88 s** (including `test_serial_vs_mpi_equivalence`, `test_prime_grid_mpi_equivalence` on `61×73` with `3` and `5` ranks, and `test_fastapi_end_to_end`).
- **CUDA Sanitizer (`compute-sanitizer --tool memcheck`)**: **`ERROR SUMMARY: 0 errors`** (`0.408 s` total on 100×100, 600 s horizon).
- **ASan / UBSan (`-DCMAKE_CXX_FLAGS="-fsanitize=address,undefined"`)**: **3/3 CTest PASSED in 2.17 s** (0 address or undefined-behavior errors).
- **Real GeoTIFF Preprocessing (`rasterio`)**: **`GeoTIFF OK: 89 x 105 crs= EPSG:32643`** (void-fill + UTM reprojection + resampling verified).
- **Cross-Backend Equivalence (100 × 100 grid, 1800 s, 61 steps)**:
  - `serial`: `hash=bc0c8c6d147f67fa`, `0.084 s`
  - `openmp` (2 threads): `hash=bc0c8c6d147f67fa`, `0.076 s` (bitwise identical)
  - `mpi` (2 ranks, `--oversubscribe`): `hash=bc0c8c6d147f67fa`, `0.069 s` (bitwise identical)
  - `hybrid` (2 ranks × 1 thread): `hash=bc0c8c6d147f67fa`, `0.072 s` (bitwise identical)
  - `cuda` (Tesla T4): `0.348 s` (`compute=0.022 s`), **`CUDA vs Serial max |dmax| diff = 0.0`**

### 1000 × 1000 6-Hour Reference Benchmark — 300 s Gate PASSED on GPU

| Backend / Precision | Platform | Compute (s) | Halo (s) | Reduce (s) | I/O (s) | Total (s) | vs Laptop Serial | 300 s Gate |
|---|---|---:|---:|---:|---:|---:|---:|:---:|
| `cuda` (`float64`) | Colab Tesla T4 | 47.28 | 0.09 | 3.54 | 0.32 | **61.68** | **32.0×** | **PASS** |
| `cuda` (`float32`) | Colab Tesla T4 | 5.39 | 0.08 | 0.85 | 0.18 | **16.92** | **116.8×** | **PASS** |

## 3. Bottleneck Analysis
1. **Memory Bandwidth & Double Precision**: The 5-point Rusanov stencil is memory-bandwidth bound (~150 FLOPs/cell vs ~80 bytes/cell transferred in `float64`). On a laptop's dual-channel memory bus, 2 MPI ranks saturate memory bandwidth (`1.83×` speedup, `91.3%` efficiency).
2. **Core Oversubscription & `MPI_Allreduce` Synchronization**: At 4 and 8 ranks on this laptop, `Reduce` (`MPI_Allreduce(MIN)` every step) and `Halo` (`MPI_Isend`/`Irecv`) grow from `15.6 s` (2 ranks) to `727.9 s` + `440.0 s` (8 ranks) due to OS context-switching across fewer physical cores.
3. **300 s Target Gap on Laptop CPU**: On this single laptop CPU without GPU or OpenMP, the fastest 1000×1000 `float64` run was `1082.65 s` (vs 300 s target). Meeting `< 300 s` on 1000×1000 requires either:
   - Running on a multi-socket/8+ core node with `OpenMP` or `Hybrid MPI+OpenMP` (and `-DFLOODWATCH_USE_FLOAT=ON` to halve memory traffic), or
   - Running on a CUDA GPU (`cuda` / `mpicuda`), where 1000×1000 stencil bandwidth is 10–30× higher, or
   - Using an active-cell dry-skip mask / 120–150 m resolution.

## 4. Limitations & Future Work
- **First-Order Accuracy**: Rusanov + explicit Euler is diffusive at sharp fronts; a second-order MUSCL-Hancock reconstruction with minmod slope limiting would sharpen flood wave fronts.
- **SRTM Vertical Error & Bathymetry**: SRTM has ±5–10 m vertical noise and lacks underwater river-channel bathymetry; operational use should burn hydrographic river networks into the DEM and calibrate Manning's $n$ against gauge data.
- **PCIe / NVLink**: In multi-GPU `mpicuda`, non-CUDA-aware MPI stages halos through host memory over PCIe; enabling `--cuda-aware-mpi` with NVLink avoids host round-trips.
