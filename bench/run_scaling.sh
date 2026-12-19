#!/usr/bin/env bash
set -euo pipefail

SOLVER="${FW_SOLVER_BIN:-./build/floodwatch_solver}"
OUT_JSON="bench/latest_benchmarks.json"
WORK="bench/tmp_runs"
mkdir -p "$WORK"

python3 -m preprocess.synth_data --out "$WORK/data_ref" --nx 1000 --ny 1000 --dx 90

echo "Running Serial baseline (1000x1000, 6h)..."
"$SOLVER" --backend serial --job-dir "$WORK/serial" \
  --dem-bin "$WORK/data_ref/dem.bin" --dem-meta "$WORK/data_ref/dem_meta.json" \
  --rainfall "$WORK/data_ref/rainfall.csv" --villages "$WORK/data_ref/villages.csv"

for T in 1 2 4 8; do
  echo "Running OpenMP threads=$T..."
  OMP_NUM_THREADS=$T "$SOLVER" --backend openmp --threads "$T" --job-dir "$WORK/omp_t$T" \
    --dem-bin "$WORK/data_ref/dem.bin" --dem-meta "$WORK/data_ref/dem_meta.json" \
    --rainfall "$WORK/data_ref/rainfall.csv" --villages "$WORK/data_ref/villages.csv"
done

if command -v mpirun >/dev/null 2>&1; then
  for R in 1 2 4 8; do
    echo "Running MPI strong scaling ranks=$R..."
    mpirun -n "$R" "$SOLVER" --backend mpi --job-dir "$WORK/mpi_r$R" \
      --dem-bin "$WORK/data_ref/dem.bin" --dem-meta "$WORK/data_ref/dem_meta.json" \
      --rainfall "$WORK/data_ref/rainfall.csv" --villages "$WORK/data_ref/villages.csv"
  done

  echo "Running Hybrid 2 ranks x 4 threads..."
  OMP_NUM_THREADS=4 mpirun -n 2 "$SOLVER" --backend hybrid --threads 4 --job-dir "$WORK/hybrid_2x4" \
    --dem-bin "$WORK/data_ref/dem.bin" --dem-meta "$WORK/data_ref/dem_meta.json" \
    --rainfall "$WORK/data_ref/rainfall.csv" --villages "$WORK/data_ref/villages.csv"
fi

python3 bench/plot_scaling.py --work "$WORK" --out "$OUT_JSON"
