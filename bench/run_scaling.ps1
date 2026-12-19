param(
    [int]$Nx = 1000,
    [int]$Ny = 1000,
    [double]$Horizon = 21600.0
)

$ErrorActionPreference = "Stop"
$env:PATH = "C:\msys64\ucrt64\bin;C:\Program Files\Microsoft MPI\Bin;" + $env:PATH
$Solver = "build\floodwatch_solver.exe"
$Work = "bench\tmp_runs"
New-Item -ItemType Directory -Force -Path $Work | Out-Null

Write-Host "Generating ${Nx}x${Ny} synthetic basin..."
python -m preprocess.synth_data --out "$Work\data_ref" --nx $Nx --ny $Ny --dx 90

Write-Host "Running Serial baseline..."
& $Solver --backend serial --horizon $Horizon --job-dir "$Work\serial" `
  --dem-bin "$Work\data_ref\dem.bin" --dem-meta "$Work\data_ref\dem_meta.json" `
  --rainfall "$Work\data_ref\rainfall.csv" --villages "$Work\data_ref\villages.csv"

foreach ($R in @(2, 4, 8)) {
    Write-Host "Running MPI strong scaling (ranks=$R)..."
    mpiexec -n $R $Solver --backend mpi --horizon $Horizon --job-dir "$Work\mpi_r$R" `
      --dem-bin "$Work\data_ref\dem.bin" --dem-meta "$Work\data_ref\dem_meta.json" `
      --rainfall "$Work\data_ref\rainfall.csv" --villages "$Work\data_ref\villages.csv"
}

# Weak scaling: 500x500 per rank (1, 2, 4 ranks)
foreach ($Spec in @(@{R=1; Nx=500; Ny=500}, @{R=2; Nx=707; Ny=707}, @{R=4; Nx=1000; Ny=1000})) {
    $R = $Spec.R; $wnx = $Spec.Nx; $wny = $Spec.Ny
    $wdata = "$Work\data_weak_r$R"
    python -m preprocess.synth_data --out $wdata --nx $wnx --ny $wny --dx 90
    Write-Host "Running MPI weak scaling (ranks=$R, ${wnx}x${wny})..."
    mpiexec -n $R $Solver --backend mpi --horizon $Horizon --job-dir "$Work\weak_r$R" `
      --dem-bin "$wdata\dem.bin" --dem-meta "$wdata\dem_meta.json" `
      --rainfall "$wdata\rainfall.csv" --villages "$wdata\villages.csv"
}

python bench\plot_scaling.py --work $Work --out "bench\latest_benchmarks.json"
