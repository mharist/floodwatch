/*
 * CUDA SWE Stencil & Reduction Kernels (solver/src/cuda_kernels.cu)
 *
 * Parallel strategy:
 *   - One thread per cell, grouped into 16x16 thread blocks.
 *   - Shared-memory tiling: each block loads an (18x18) tile (16x16 interior +
 *     1-cell apron) of (h, hu, hv, z) into __shared__ memory before evaluating
 *     the 4 Rusanov face fluxes, reducing global memory bandwidth by ~4x.
 *   - Block-level tree reduction in __shared__ memory followed by a small
 *     second-stage reduction on the host/device for global max wave speed and
 *     max depth.
 *   - Two CUDA streams (stream_interior, stream_halo) allow interior cells
 *     [2..ny-1, 2..nx-1] to execute concurrently with boundary halo transfers.
 */

#include "backend.hpp"
#include <cuda_runtime.h>
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <stdexcept>
#include <vector>

#define CUDA_CHECK(call)                                                        \
    do {                                                                        \
        cudaError_t err__ = (call);                                             \
        if (err__ != cudaSuccess) {                                             \
            throw std::runtime_error(std::string("CUDA error: ") +              \
                                     cudaGetErrorString(err__));                \
        }                                                                       \
    } while (0)

namespace fw {

constexpr int TILE_X = 16;
constexpr int TILE_Y = 16;

struct CudaContext {
    int nx = 0;
    int ny = 0;
    int stride = 0;
    int rows = 0;
    std::size_t n_cells = 0;
    bool cuda_aware_mpi = false;

    real_t *d_h = nullptr, *d_hu = nullptr, *d_hv = nullptr;
    real_t *d_hn = nullptr, *d_hun = nullptr, *d_hvn = nullptr;
    real_t *d_z = nullptr, *d_rain = nullptr;
    real_t *d_dmax = nullptr, *d_hzmax = nullptr, *d_arrival = nullptr;

    real_t *d_block_max = nullptr;
    int max_blocks = 0;
    std::vector<real_t> h_block_max;

    // Halo pack/unpack device buffers (3 fields: h, hu, hv)
    real_t *d_send_top = nullptr, *d_send_bot = nullptr;
    real_t *d_recv_top = nullptr, *d_recv_bot = nullptr;
    real_t *d_send_left = nullptr, *d_send_right = nullptr;
    real_t *d_recv_left = nullptr, *d_recv_right = nullptr;

    // Host staging buffers for non-CUDA-aware MPI
    std::vector<real_t> h_send_top, h_send_bot, h_recv_top, h_recv_bot;
    std::vector<real_t> h_send_left, h_send_right, h_recv_left, h_recv_right;

    cudaStream_t stream_interior = nullptr;
    cudaStream_t stream_halo = nullptr;
};

__device__ __forceinline__ void d_rusanov_face(
    real_t hL, real_t qnL, real_t qtL, real_t zL,
    real_t hR, real_t qnR, real_t qtR, real_t zR,
    real_t eps_dry,
    real_t& f0, real_t& f1, real_t& f2, real_t& pL, real_t& pR) {

    const real_t zero = static_cast<real_t>(0);
    const real_t half = static_cast<real_t>(0.5);
    const real_t g = static_cast<real_t>(9.81);

    const real_t unL = (hL > eps_dry) ? (qnL / hL) : zero;
    const real_t unR = (hR > eps_dry) ? (qnR / hR) : zero;
    const real_t utL = (hL > eps_dry) ? (qtL / hL) : zero;
    const real_t utR = (hR > eps_dry) ? (qtR / hR) : zero;

    const real_t zf = (zL > zR) ? zL : zR;
    const real_t hl = ((hL + zL - zf) > zero) ? (hL + zL - zf) : zero;
    const real_t hr = ((hR + zR - zf) > zero) ? (hR + zR - zf) : zero;

    const real_t aL = fabs(unL) + sqrt(g * hl);
    const real_t aR = fabs(unR) + sqrt(g * hr);
    const real_t a = (aL > aR) ? aL : aR;

    const real_t ql = hl * unL;
    const real_t qr = hr * unR;

    f0 = half * (ql + qr) - half * a * (hr - hl);
    f1 = half * (ql * unL + half * g * hl * hl + qr * unR + half * g * hr * hr) -
         half * a * (qr - ql);
    f2 = half * (hl * unL * utL + hr * unR * utR) -
         half * a * (hr * utR - hl * utL);
    pL = half * g * (hL * hL - hl * hl);
    pR = half * g * (hR * hR - hr * hr);
}

__global__ void k_swe_step_tiled(
    const real_t* __restrict__ h,
    const real_t* __restrict__ hu,
    const real_t* __restrict__ hv,
    const real_t* __restrict__ z,
    const real_t* __restrict__ rain,
    real_t* __restrict__ hn,
    real_t* __restrict__ hun,
    real_t* __restrict__ hvn,
    int stride, int j_beg, int j_end, int i_beg, int i_end,
    real_t dt, real_t dx, real_t manning, real_t eps_dry) {

    __shared__ real_t sh_h[TILE_Y + 2][TILE_X + 2];
    __shared__ real_t sh_hu[TILE_Y + 2][TILE_X + 2];
    __shared__ real_t sh_hv[TILE_Y + 2][TILE_X + 2];
    __shared__ real_t sh_z[TILE_Y + 2][TILE_X + 2];

    const int ti = threadIdx.x;
    const int tj = threadIdx.y;
    const int i = i_beg + blockIdx.x * TILE_X + ti;
    const int j = j_beg + blockIdx.y * TILE_Y + tj;

    const int si = ti + 1;
    const int sj = tj + 1;

    // Load center cell
    if (j <= j_end && i <= i_end) {
        const std::size_t c = static_cast<std::size_t>(j) * stride + i;
        sh_h[sj][si] = h[c];
        sh_hu[sj][si] = hu[c];
        sh_hv[sj][si] = hv[c];
        sh_z[sj][si] = z[c];

        if (ti == 0) {
            const std::size_t w = c - 1;
            sh_h[sj][0] = h[w]; sh_hu[sj][0] = hu[w]; sh_hv[sj][0] = hv[w]; sh_z[sj][0] = z[w];
        }
        if (ti == TILE_X - 1 || i == i_end) {
            const std::size_t e = c + 1;
            sh_h[sj][si + 1] = h[e]; sh_hu[sj][si + 1] = hu[e]; sh_hv[sj][si + 1] = hv[e]; sh_z[sj][si + 1] = z[e];
        }
        if (tj == 0) {
            const std::size_t s = c - stride;
            sh_h[0][si] = h[s]; sh_hu[0][si] = hu[s]; sh_hv[0][si] = hv[s]; sh_z[0][si] = z[s];
        }
        if (tj == TILE_Y - 1 || j == j_end) {
            const std::size_t n = c + stride;
            sh_h[sj + 1][si] = h[n]; sh_hu[sj + 1][si] = hu[n]; sh_hv[sj + 1][si] = hv[n]; sh_z[sj + 1][si] = z[n];
        }
    }
    __syncthreads();

    if (j > j_end || i > i_end) return;

    const real_t hc = sh_h[sj][si];
    const real_t huc = sh_hu[sj][si];
    const real_t hvc = sh_hv[sj][si];
    const real_t zc = sh_z[sj][si];

    real_t fe0, fe1, fe2, pe, tmp;
    real_t fw0, fw1, fw2, pw;
    real_t fn0, fn1, fn2, pn;
    real_t fs0, fs1, fs2, ps;

    d_rusanov_face(hc, huc, hvc, zc,
                   sh_h[sj][si + 1], sh_hu[sj][si + 1], sh_hv[sj][si + 1], sh_z[sj][si + 1],
                   eps_dry, fe0, fe1, fe2, pe, tmp);
    d_rusanov_face(sh_h[sj][si - 1], sh_hu[sj][si - 1], sh_hv[sj][si - 1], sh_z[sj][si - 1],
                   hc, huc, hvc, zc,
                   eps_dry, fw0, fw1, fw2, tmp, pw);
    d_rusanov_face(hc, hvc, huc, zc,
                   sh_h[sj + 1][si], sh_hv[sj + 1][si], sh_hu[sj + 1][si], sh_z[sj + 1][si],
                   eps_dry, fn0, fn1, fn2, pn, tmp);
    d_rusanov_face(sh_h[sj - 1][si], sh_hv[sj - 1][si], sh_hu[sj - 1][si], sh_z[sj - 1][si],
                   hc, hvc, huc, zc,
                   eps_dry, fs0, fs1, fs2, tmp, ps);

    const std::size_t c = static_cast<std::size_t>(j) * stride + i;
    const real_t r = dt / dx;
    const real_t g = static_cast<real_t>(9.81);

    real_t h_new = hc - r * ((fe0 - fw0) + (fn0 - fs0)) + dt * rain[c];
    real_t qx = huc - r * ((fe1 + pe) - (fw1 + pw) + (fn2 - fs2));
    real_t qy = hvc - r * ((fn1 + pn) - (fs1 + ps) + (fe2 - fw2));

    if (h_new < eps_dry) {
        h_new = (h_new > static_cast<real_t>(0)) ? h_new : static_cast<real_t>(0);
        qx = static_cast<real_t>(0);
        qy = static_cast<real_t>(0);
    } else {
        const real_t sp = sqrt(qx * qx + qy * qy) / h_new;
        const real_t denom = static_cast<real_t>(1) +
            dt * g * manning * manning * sp / pow(h_new, static_cast<real_t>(4.0 / 3.0));
        qx /= denom;
        qy /= denom;
    }

    hn[c] = h_new;
    hun[c] = qx;
    hvn[c] = qy;
}

__global__ void k_max_speed_reduce(const real_t* __restrict__ h,
                                   const real_t* __restrict__ hu,
                                   const real_t* __restrict__ hv,
                                   real_t* __restrict__ block_max,
                                   int ny, int nx, int stride, real_t eps_dry) {
    __shared__ real_t sdata[256];
    const int tid = threadIdx.x;
    const int total = ny * nx;
    int idx = blockIdx.x * blockDim.x + tid;

    real_t local_max = static_cast<real_t>(0);
    const real_t g = static_cast<real_t>(9.81);
    while (idx < total) {
        const int j = (idx / nx) + 1;
        const int i = (idx % nx) + 1;
        const std::size_t c = static_cast<std::size_t>(j) * stride + i;
        const real_t hc = h[c];
        if (hc > eps_dry) {
            const real_t u = fabs(hu[c]) / hc;
            const real_t v = fabs(hv[c]) / hc;
            const real_t s = ((u > v) ? u : v) + sqrt(g * hc);
            if (s > local_max) local_max = s;
        }
        idx += blockDim.x * gridDim.x;
    }

    sdata[tid] = local_max;
    __syncthreads();

    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (tid < s) {
            if (sdata[tid + s] > sdata[tid]) sdata[tid] = sdata[tid + s];
        }
        __syncthreads();
    }
    if (tid == 0) block_max[blockIdx.x] = sdata[0];
}

__global__ void k_max_val_reduce(const real_t* __restrict__ arr,
                                 real_t* __restrict__ block_max,
                                 int ny, int nx, int stride) {
    __shared__ real_t sdata[256];
    const int tid = threadIdx.x;
    const int total = ny * nx;
    int idx = blockIdx.x * blockDim.x + tid;

    real_t local_max = static_cast<real_t>(0);
    while (idx < total) {
        const int j = (idx / nx) + 1;
        const int i = (idx % nx) + 1;
        const real_t val = arr[static_cast<std::size_t>(j) * stride + i];
        if (val > local_max) local_max = val;
        idx += blockDim.x * gridDim.x;
    }
    sdata[tid] = local_max;
    __syncthreads();
    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (tid < s && sdata[tid + s] > sdata[tid]) sdata[tid] = sdata[tid + s];
        __syncthreads();
    }
    if (tid == 0) block_max[blockIdx.x] = sdata[0];
}

__global__ void k_update_diagnostics(const real_t* __restrict__ h,
                                     const real_t* __restrict__ hu,
                                     const real_t* __restrict__ hv,
                                     real_t* __restrict__ dmax,
                                     real_t* __restrict__ hzmax,
                                     real_t* __restrict__ arrival_min,
                                     int ny, int nx, int stride,
                                     real_t t_min, real_t arrival_depth_m) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x + 1;
    const int j = blockIdx.y * blockDim.y + threadIdx.y + 1;
    if (j > ny || i > nx) return;

    const std::size_t c = static_cast<std::size_t>(j) * stride + i;
    const real_t hc = h[c];
    if (hc > dmax[c]) dmax[c] = hc;
    if (hc > static_cast<real_t>(1.0e-3)) {
        const real_t sp = hypot(hu[c], hv[c]) / hc;
        const real_t hz = hc * sp;
        if (hz > hzmax[c]) hzmax[c] = hz;
    }
    if (arrival_min[c] < static_cast<real_t>(0) && hc > arrival_depth_m) {
        arrival_min[c] = t_min;
    }
}

__global__ void k_outflow_bc(real_t* __restrict__ h,
                             real_t* __restrict__ hu,
                             real_t* __restrict__ hv,
                             int ny, int nx, int stride, int rows,
                             bool top_open, bool bot_open,
                             bool left_open, bool right_open) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < stride) {
        if (top_open) {
            h[idx] = h[stride + idx];
            hu[idx] = hu[stride + idx];
            hv[idx] = hv[stride + idx];
        }
        if (bot_open) {
            const int bot = (ny + 1) * stride + idx;
            const int src = ny * stride + idx;
            h[bot] = h[src]; hu[bot] = hu[src]; hv[bot] = hv[src];
        }
    }
    if (idx < rows) {
        if (left_open) {
            const int dst = idx * stride;
            h[dst] = h[dst + 1]; hu[dst] = hu[dst + 1]; hv[dst] = hv[dst + 1];
        }
        if (right_open) {
            const int dst = idx * stride + nx + 1;
            const int src = idx * stride + nx;
            h[dst] = h[src]; hu[dst] = hu[src]; hv[dst] = hv[src];
        }
    }
}

// Forward declarations from cuda_halo.cu
void cuda_begin_halo(CudaContext* ctx, const MpiDecomp& decomp,
                     std::vector<MPI_Request>& reqs);
void cuda_end_halo(CudaContext* ctx, const MpiDecomp& decomp,
                   std::vector<MPI_Request>& reqs);

CudaContext* cuda_create_context(const GridState& g, const MpiDecomp& decomp,
                                 int gpu_id, bool cuda_aware_mpi) {
    int count = 0;
    CUDA_CHECK(cudaGetDeviceCount(&count));
    if (count <= 0) throw std::runtime_error("No CUDA-capable GPU detected");
    CUDA_CHECK(cudaSetDevice((decomp.rank + gpu_id) % count));

    auto* ctx = new CudaContext();
    ctx->nx = g.nx;
    ctx->ny = g.ny;
    ctx->stride = g.stride;
    ctx->rows = g.rows;
    ctx->n_cells = g.total_cells();
    ctx->cuda_aware_mpi = cuda_aware_mpi;

    const std::size_t bytes = ctx->n_cells * sizeof(real_t);
    CUDA_CHECK(cudaMalloc(&ctx->d_h, bytes));
    CUDA_CHECK(cudaMalloc(&ctx->d_hu, bytes));
    CUDA_CHECK(cudaMalloc(&ctx->d_hv, bytes));
    CUDA_CHECK(cudaMalloc(&ctx->d_hn, bytes));
    CUDA_CHECK(cudaMalloc(&ctx->d_hun, bytes));
    CUDA_CHECK(cudaMalloc(&ctx->d_hvn, bytes));
    CUDA_CHECK(cudaMalloc(&ctx->d_z, bytes));
    CUDA_CHECK(cudaMalloc(&ctx->d_rain, bytes));
    CUDA_CHECK(cudaMalloc(&ctx->d_dmax, bytes));
    CUDA_CHECK(cudaMalloc(&ctx->d_hzmax, bytes));
    CUDA_CHECK(cudaMalloc(&ctx->d_arrival, bytes));

    CUDA_CHECK(cudaMemcpy(ctx->d_h, g.h.data(), bytes, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(ctx->d_hu, g.hu.data(), bytes, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(ctx->d_hv, g.hv.data(), bytes, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(ctx->d_z, g.z.data(), bytes, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(ctx->d_rain, g.rain.data(), bytes, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(ctx->d_dmax, g.dmax.data(), bytes, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(ctx->d_hzmax, g.hzmax.data(), bytes, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(ctx->d_arrival, g.arrival_min.data(), bytes, cudaMemcpyHostToDevice));

    ctx->max_blocks = 256;
    CUDA_CHECK(cudaMalloc(&ctx->d_block_max, ctx->max_blocks * sizeof(real_t)));
    ctx->h_block_max.resize(ctx->max_blocks);

    const std::size_t row_bytes = static_cast<std::size_t>(3 * ctx->stride) * sizeof(real_t);
    const std::size_t col_bytes = static_cast<std::size_t>(3 * ctx->rows) * sizeof(real_t);
    CUDA_CHECK(cudaMalloc(&ctx->d_send_top, row_bytes));
    CUDA_CHECK(cudaMalloc(&ctx->d_send_bot, row_bytes));
    CUDA_CHECK(cudaMalloc(&ctx->d_recv_top, row_bytes));
    CUDA_CHECK(cudaMalloc(&ctx->d_recv_bot, row_bytes));
    CUDA_CHECK(cudaMalloc(&ctx->d_send_left, col_bytes));
    CUDA_CHECK(cudaMalloc(&ctx->d_send_right, col_bytes));
    CUDA_CHECK(cudaMalloc(&ctx->d_recv_left, col_bytes));
    CUDA_CHECK(cudaMalloc(&ctx->d_recv_right, col_bytes));

    ctx->h_send_top.resize(3 * ctx->stride);
    ctx->h_send_bot.resize(3 * ctx->stride);
    ctx->h_recv_top.resize(3 * ctx->stride);
    ctx->h_recv_bot.resize(3 * ctx->stride);
    ctx->h_send_left.resize(3 * ctx->rows);
    ctx->h_send_right.resize(3 * ctx->rows);
    ctx->h_recv_left.resize(3 * ctx->rows);
    ctx->h_recv_right.resize(3 * ctx->rows);

    CUDA_CHECK(cudaStreamCreate(&ctx->stream_interior));
    CUDA_CHECK(cudaStreamCreate(&ctx->stream_halo));
    return ctx;
}

void cuda_destroy_context(CudaContext* ctx) {
    if (!ctx) return;
    cudaFree(ctx->d_h); cudaFree(ctx->d_hu); cudaFree(ctx->d_hv);
    cudaFree(ctx->d_hn); cudaFree(ctx->d_hun); cudaFree(ctx->d_hvn);
    cudaFree(ctx->d_z); cudaFree(ctx->d_rain);
    cudaFree(ctx->d_dmax); cudaFree(ctx->d_hzmax); cudaFree(ctx->d_arrival);
    cudaFree(ctx->d_block_max);
    cudaFree(ctx->d_send_top); cudaFree(ctx->d_send_bot);
    cudaFree(ctx->d_recv_top); cudaFree(ctx->d_recv_bot);
    cudaFree(ctx->d_send_left); cudaFree(ctx->d_send_right);
    cudaFree(ctx->d_recv_left); cudaFree(ctx->d_recv_right);
    cudaStreamDestroy(ctx->stream_interior);
    cudaStreamDestroy(ctx->stream_halo);
    delete ctx;
}

void cuda_upload_rain(CudaContext* ctx, const GridState& g) {
    CUDA_CHECK(cudaMemcpyAsync(ctx->d_rain, g.rain.data(),
                               ctx->n_cells * sizeof(real_t),
                               cudaMemcpyHostToDevice, ctx->stream_interior));
    CUDA_CHECK(cudaStreamSynchronize(ctx->stream_interior));
}

double cuda_max_speed(CudaContext* ctx, real_t eps_dry, PhaseTimers& timers) {
    ScopedTimer t(timers.reduce);
    const int threads = 256;
    const int blocks = std::min(ctx->max_blocks, (ctx->ny * ctx->nx + threads - 1) / threads);
    k_max_speed_reduce<<<blocks, threads, 0, ctx->stream_interior>>>(
        ctx->d_h, ctx->d_hu, ctx->d_hv, ctx->d_block_max,
        ctx->ny, ctx->nx, ctx->stride, eps_dry);
    CUDA_CHECK(cudaMemcpyAsync(ctx->h_block_max.data(), ctx->d_block_max,
                               blocks * sizeof(real_t), cudaMemcpyDeviceToHost,
                               ctx->stream_interior));
    CUDA_CHECK(cudaStreamSynchronize(ctx->stream_interior));
    real_t vmax = static_cast<real_t>(0);
    for (int i = 0; i < blocks; ++i) {
        if (ctx->h_block_max[i] > vmax) vmax = ctx->h_block_max[i];
    }
    return static_cast<double>(vmax);
}

void cuda_step_overlap(CudaContext* ctx, const MpiDecomp& decomp,
                       real_t dt, real_t dx, real_t manning, real_t eps_dry,
                       double t_min, real_t arrival_depth_m,
                       double /*inflow_m3s*/, const std::vector<InflowCell>& /*inflow_cells*/,
                       PhaseTimers& timers) {
    // 1. Begin non-blocking GPU halo exchange on stream_halo
    std::vector<MPI_Request> reqs;
    {
        ScopedTimer t(timers.halo);
        const int max_dim = std::max(ctx->stride, ctx->rows);
        k_outflow_bc<<<(max_dim + 255) / 256, 256, 0, ctx->stream_halo>>>(
            ctx->d_h, ctx->d_hu, ctx->d_hv, ctx->ny, ctx->nx, ctx->stride, ctx->rows,
            decomp.nbr_top < 0, decomp.nbr_bot < 0,
            decomp.nbr_left < 0, decomp.nbr_right < 0);
        if (decomp.size > 1) {
            cuda_begin_halo(ctx, decomp, reqs);
        }
    }

    // 2. Overlap: compute interior cells [2..ny-1, 2..nx-1] on stream_interior
    {
        ScopedTimer t(timers.compute);
        if (ctx->ny > 2 && ctx->nx > 2) {
            const dim3 block(TILE_X, TILE_Y);
            const dim3 grid(((ctx->nx - 2) + TILE_X - 1) / TILE_X,
                            ((ctx->ny - 2) + TILE_Y - 1) / TILE_Y);
            k_swe_step_tiled<<<grid, block, 0, ctx->stream_interior>>>(
                ctx->d_h, ctx->d_hu, ctx->d_hv, ctx->d_z, ctx->d_rain,
                ctx->d_hn, ctx->d_hun, ctx->d_hvn,
                ctx->stride, 2, ctx->ny - 1, 2, ctx->nx - 1,
                dt, dx, manning, eps_dry);
        }
    }

    // 3. Finish halo exchange on stream_halo
    if (decomp.size > 1) {
        ScopedTimer t(timers.halo);
        cuda_end_halo(ctx, decomp, reqs);
    }

    // 4. Compute boundary strips on stream_halo
    {
        ScopedTimer t(timers.compute);
        const dim3 block(TILE_X, TILE_Y);
        auto launch_strip = [&](int jb, int je, int ib, int ie) {
            if (jb > je || ib > ie) return;
            const dim3 grid((ie - ib + 1 + TILE_X - 1) / TILE_X,
                            (je - jb + 1 + TILE_Y - 1) / TILE_Y);
            k_swe_step_tiled<<<grid, block, 0, ctx->stream_halo>>>(
                ctx->d_h, ctx->d_hu, ctx->d_hv, ctx->d_z, ctx->d_rain,
                ctx->d_hn, ctx->d_hun, ctx->d_hvn,
                ctx->stride, jb, je, ib, ie, dt, dx, manning, eps_dry);
        };
        launch_strip(1, 1, 1, ctx->nx);
        if (ctx->ny > 1) launch_strip(ctx->ny, ctx->ny, 1, ctx->nx);
        if (ctx->ny > 2) {
            launch_strip(2, ctx->ny - 1, 1, 1);
            if (ctx->nx > 1) launch_strip(2, ctx->ny - 1, ctx->nx, ctx->nx);
        }
        CUDA_CHECK(cudaStreamSynchronize(ctx->stream_interior));
        CUDA_CHECK(cudaStreamSynchronize(ctx->stream_halo));

        std::swap(ctx->d_h, ctx->d_hn);
        std::swap(ctx->d_hu, ctx->d_hun);
        std::swap(ctx->d_hv, ctx->d_hvn);

        const dim3 dgrid((ctx->nx + TILE_X - 1) / TILE_X,
                         (ctx->ny + TILE_Y - 1) / TILE_Y);
        k_update_diagnostics<<<dgrid, block, 0, ctx->stream_interior>>>(
            ctx->d_h, ctx->d_hu, ctx->d_hv,
            ctx->d_dmax, ctx->d_hzmax, ctx->d_arrival,
            ctx->ny, ctx->nx, ctx->stride,
            static_cast<real_t>(t_min), arrival_depth_m);
        CUDA_CHECK(cudaStreamSynchronize(ctx->stream_interior));
    }
}

void cuda_download_state(CudaContext* ctx, GridState& g) {
    const std::size_t bytes = ctx->n_cells * sizeof(real_t);
    CUDA_CHECK(cudaMemcpy(g.h.data(), ctx->d_h, bytes, cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(g.hu.data(), ctx->d_hu, bytes, cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(g.hv.data(), ctx->d_hv, bytes, cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(g.dmax.data(), ctx->d_dmax, bytes, cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(g.hzmax.data(), ctx->d_hzmax, bytes, cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(g.arrival_min.data(), ctx->d_arrival, bytes, cudaMemcpyDeviceToHost));
}

double cuda_max_depth(CudaContext* ctx) {
    const int threads = 256;
    const int blocks = std::min(ctx->max_blocks, (ctx->ny * ctx->nx + threads - 1) / threads);
    k_max_val_reduce<<<blocks, threads, 0, ctx->stream_interior>>>(
        ctx->d_dmax, ctx->d_block_max, ctx->ny, ctx->nx, ctx->stride);
    CUDA_CHECK(cudaMemcpy(ctx->h_block_max.data(), ctx->d_block_max,
                          blocks * sizeof(real_t), cudaMemcpyDeviceToHost));
    real_t dmax = static_cast<real_t>(0);
    for (int i = 0; i < blocks; ++i) {
        if (ctx->h_block_max[i] > dmax) dmax = ctx->h_block_max[i];
    }
    return static_cast<double>(dmax);
}

} // namespace fw
