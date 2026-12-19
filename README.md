# FloodWatch

**2D Shallow Water Equations (SWE) Basin Flood Forecasting Platform**

FloodWatch computes a 6-hour river-basin flood forecast from SRTM elevation (GeoTIFF) and station rainfall records (CSV), producing hourly water-depth maps, maximum-depth and flood-arrival-time overlays, and a ranked list of villages at risk.

## Features
- **C++17 HPC Solver (`solver/`)** with runtime-selectable backends (`--backend serial|openmp|mpi|hybrid|cuda|mpicuda`).
- **Physics**: Cell-centred finite volume method, Rusanov (local Lax-Friedrichs) Riemann solver, Audusse hydrostatic reconstruction for well-balanced bed slopes & wet/dry fronts, semi-implicit Manning friction, IDW + linear rainfall source term, open outflow + optional upstream inflow hydrograph.
- **Parallelism**: 2D MPI Cartesian decomposition (`MPI_Cart_create`), non-blocking `MPI_Isend`/`MPI_Irecv` overlapped with interior stencil compute, `MPI_Allreduce(MIN)` global CFL time step, OpenMP `collapse(2)` + `reduction(max)`, and CUDA shared-memory tiled kernels with dual-stream halo overlap.
- **Full-Stack Web UI**: FastAPI queued job manager (`backend/`) + Leaflet interactive map (`frontend/`) with time slider, village risk table, CSV/GeoJSON export, and live phase-timing & scaling panels.

## Build Instructions

### 1. Laptop / CPU-only (graceful feature detection)
```bash
cmake -B build -G Ninja -DCMAKE_BUILD_TYPE=Release
cmake --build build -j
ctest --test-dir build --output-on-failure
```
If CUDA or OpenMP or MPI are absent, CMake detects what is available and builds cleanly (`FW_HAS_CUDA=0`, etc.).

### 2. GPU Cluster (CUDA + MPI + OpenMP)
```bash
cmake -B build -DCMAKE_BUILD_TYPE=Release -DFLOODWATCH_ENABLE_CUDA=ON -DFLOODWATCH_ENABLE_MPI=ON
cmake --build build -j
ctest --test-dir build --output-on-failure
```

## Quick Start

```bash
# 1. Generate a synthetic basin (no external SRTM required)
python -m preprocess.synth_data --out data --nx 200 --ny 200 --dx 90

# 2. Run the solver directly (e.g., 4 MPI ranks)
mpirun -n 4 ./build/floodwatch_solver --backend mpi --job-dir results/demo \
  --dem-bin data/dem.bin --dem-meta data/dem_meta.json \
  --rainfall data/rainfall.csv --villages data/villages.csv

# 3. Start the web UI
uvicorn backend.api:app --host 0.0.0.0 --port 8000
# Open http://localhost:8000
```

## Docker / Compose
```bash
docker-compose up --build
```
