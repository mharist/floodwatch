# FloodWatch: Core Numerical & HPC Concepts

## 1. Shallow Water Equations (SWE)
Floods are horizontally wide compared to their vertical depth ($h \ll L$), so integrating the 3D Navier–Stokes equations vertically yields the 2D depth-averaged Shallow Water Equations for water depth $h$ and conserved momenta $(hu, hv)$:

$$\frac{\partial h}{\partial t} + \frac{\partial (hu)}{\partial x} + \frac{\partial (hv)}{\partial y} = R(x,y,t)$$
$$\frac{\partial (hu)}{\partial t} + \frac{\partial (hu^2 + \frac{1}{2}gh^2)}{\partial x} + \frac{\partial (huv)}{\partial y} = -gh\frac{\partial z}{\partial x} - \frac{g n^2 |u| u}{h^{1/3}}$$
$$\frac{\partial (hv)}{\partial t} + \frac{\partial (huv)}{\partial x} + \frac{\partial (hv^2 + \frac{1}{2}gh^2)}{\partial y} = -gh\frac{\partial z}{\partial y} - \frac{g n^2 |u| v}{h^{1/3}}$$

Here $z(x,y)$ is bed elevation, $g = 9.81\text{ m/s}^2$, $n$ is Manning's roughness coefficient, and $R$ is the rainfall rate in $\text{m/s}$.

## 2. Finite Volume Method (FVM)
Each grid cell stores cell-averaged conserved quantities $U = (h, hu, hv)^T$. Every explicit Euler step computes fluxes across the four cell faces and updates:
$$U_{j,i}^{n+1} = U_{j,i}^n - \frac{\Delta t}{\Delta x}\left[(F_E - F_W) + (F_N - F_S)\right] + \Delta t\, S$$
Because the flux leaving one cell across a shared face equals the flux entering its neighbour, total water mass is conserved to machine precision.

## 3. Rusanov (Local Lax–Friedrichs) Riemann Solver
At each cell face with left state $L$ and right state $R$, the Rusanov flux blends the physical fluxes with numerical dissipation scaled by the fastest local wave speed $a = \max(|u_L| + \sqrt{g h_L^*}, |u_R| + \sqrt{g h_R^*})$:
$$F_{\text{Rusanov}} = \frac{1}{2}(F(U_L) + F(U_R)) - \frac{1}{2}a\,(U_R^* - U_L^*)$$
It is positivity-preserving, simple, and fast—ideal for a 300 s operational forecast budget.

## 4. Well-Balanced Hydrostatic Reconstruction (Audusse et al.)
On sloped terrain, a flat lake at rest ($h + z = \eta_0$, $u = v = 0$) must remain still. Hydrostatic reconstruction defines a shared face bed elevation $z_f = \max(z_L, z_R)$ and clips each side's reconstructed depth:
$$h_L^* = \max(0, h_L + z_L - z_f), \qquad h_R^* = \max(0, h_R + z_R - z_f)$$
A bed-slope pressure correction $\frac{1}{2}g(h^2 - (h^*)^2)$ is added to each cell's momentum flux so that flux differences and bed-slope forces cancel identically at rest while handling wet/dry fronts cleanly.

## 5. CFL Condition
Explicit time stepping requires that no wave crosses more than one cell per step:
$$\Delta t \le \text{CFL} \cdot \frac{\Delta x}{\max_{\text{cells}}(|u| + \sqrt{gh})}, \qquad \text{CFL} = 0.4$$
Because wave speed varies with depth and velocity, $\Delta t$ is recomputed every step (capped at $\Delta t_{\max} = 30\text{ s}$).

## 6. Stencil Kernels & Memory Bandwidth
Each cell update reads only itself and its 4 orthogonal neighbours (a 5-point stencil). With ~150 FLOPs per cell and ~8–12 array accesses, the kernel is **memory-bandwidth bound** (low arithmetic intensity). Struct-of-Arrays (SoA) layout, contiguous row-major storage, and double-buffering (`h`/`hn`) maximize cache-line and coalesced GPU memory efficiency.

## 7. Domain Decomposition & Halo Cells
`MPI_Cart_create` splits the global $(n_y \times n_x)$ grid into a 2D Cartesian grid of rectangular subdomains. Each subdomain allocates a 1-cell ghost halo around its perimeter (`(ny+2) x (nx+2)`). Every step, neighbouring ranks exchange edge rows and columns; physical domain boundaries apply zero-gradient outflow (or upstream inflow hydrograph).

## 8. Global Time-Step Reduction
Every rank computes its local maximum wave speed, then `MPI_Allreduce(MPI_MIN)` agrees on a single global $\Delta t$ across all ranks. Without this, subdomains would advance at different physical times and desynchronize at the halos.

## 9. OpenMP Shared-Memory Parallelism
Within a CPU node, `#pragma omp parallel for collapse(2) schedule(static)` distributes 2D stencil rows/cells across threads with zero race conditions (gather-style writes only to `(j, i)`). Wave-speed reduction uses `#pragma omp parallel for reduction(max:vmax)`.

## 10. CUDA GPU Acceleration
- **Threads & Blocks**: One thread per cell in $16 \times 16$ thread blocks.
- **Shared-Memory Tiling**: Each block cooperatively loads an $18 \times 18$ tile (including the 1-cell apron) of `(h, hu, hv, z)` into `__shared__` memory, cutting global memory traffic by ~4x.
- **Block-then-Global Reduction**: Threads reduce max wave speed in `__shared__` memory via a binary tree, writing one value per block for final reduction.
- **GPU Halo Pack/Unpack**: Dedicated kernels pack non-contiguous left/right columns and top/bottom rows into contiguous device buffers, supporting both CUDA-aware MPI and host-staged `cudaMemcpyAsync`.

## 11. Hybrid MPI + OpenMP & Communication/Computation Overlap
Hybrid mode runs one MPI rank per socket/NUMA node and OpenMP threads within each rank, reducing halo surface-to-volume ratio compared to pure flat MPI. Both MPI and CUDA+MPI backends overlap communication and computation by posting non-blocking `MPI_Isend`/`MPI_Irecv` (on `stream_halo` for GPU) while computing the halo-independent interior `[2..ny-1, 2..nx-1]` (on `stream_interior`), then waiting for halos and updating the 1-cell boundary strips.

## 12. Rainfall IDW & Village Risk Indices
- **Spatial IDW**: Each cell weights station $k$ by $w_k = (d_k^2 + 1)^{-p/2}$ normalized by $\sum_k w_k$, with exact station-cell reproduction and linear temporal interpolation ($\text{mm/h} \to \text{m/s}$ via $\div 3.6 \times 10^6$).
- **Village Risk**: Over a $3 \times 3$ cell neighbourhood around each village, FloodWatch computes peak depth $h_{\max}$, peak hazard $H = \max(h|v|)$, and earliest arrival time ($h > 0.1\text{ m}$), classifying risk into `NONE` / `LOW` ($0.1\text{ m}$) / `MODERATE` ($0.5\text{ m}$) / `HIGH` ($1.0\text{ m}$ or $H \ge 1.0\text{ m}^2/\text{s}$) / `SEVERE` ($2.0\text{ m}$).
