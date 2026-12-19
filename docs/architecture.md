# FloodWatch Architecture

```
┌──────────────────┐   REST / Poll    ┌──────────────────────┐   spawn / mpirun   ┌───────────────────────────────┐
│  Leaflet + JS    │◄────────────────►│   FastAPI Backend    │───────────────────►│  C++17 / CUDA Solver          │
│  (frontend/)     │   PNG / JSON     │   Single-job Queue   │                    │  rank 0: scatter/gather/IO    │
└──────────────────┘                  └──────────┬───────────┘                    │  ranks: 2D Cart + Halo + SWE  │
                                                 │                                └──────────────┬────────────────┘
                                                 ▼                                               │
                                      results/<job_id>/  ◄───────────────────────────────────────┘
                                      depth_h01..h06.png, max_depth.png, arrival.png,
                                      bounds.json, villages.json, villages.csv, meta.json
```

## Pipeline per Job
1. **Preprocess (`preprocess/`)**: `terrain.py` (or `synth_data.py`) fills `-32768` SRTM voids, reprojects to UTM metres, resamples to uniform `dx`, and writes `dem.bin` + `dem_meta.json`. `rainfall.py` validates CSV records and cleans missing/NaN values.
2. **Decomposition (`solver/src/mpi_decomp.cpp`)**: `MPI_Dims_create` + `MPI_Cart_create` partitions the `(ny x nx)` grid into rectangular subdomains with a 1-cell ghost halo (`stride = nx + 2`).
3. **Time Loop (`solver/src/main.cpp`)**:
   - Refresh interpolated rainfall field every `rain_refresh_s` (900 s).
   - Compute local max wave speed `max(|u| + sqrt(gh))` via serial, OpenMP `reduction(max)`, or CUDA block reduction, then `MPI_Allreduce(MPI_MIN)` for the global CFL time step.
   - Overlap communication and computation: post `MPI_Isend`/`MPI_Irecv` (or CUDA stream halo pack/transfer), compute interior `[2..ny-1, 2..nx-1]`, wait for halos, compute boundary strips, swap double buffers, and update `dmax`, `hzmax`, and `arrival_min`.
   - Write binary snapshots hourly on rank 0 and periodic checkpoints (`ckpt_rankN.bin`).
4. **Postprocess (`postprocess/`)**: Rank-0 `.bin` outputs are rendered to transparent RGBA PNGs (`depth_hNN.png`, `max_depth.png`, `arrival.png`) + `bounds.json`, and `villages.json` is exported to GeoJSON and CSV.
