/*
 * CUDA GPU Halo Pack/Unpack & MPI Staging (solver/src/cuda_halo.cu)
 *
 * Parallel strategy:
 *   - GPU pack/unpack kernels gather non-contiguous column edges (and contiguous
 *     row edges) for all 3 state fields (h, hu, hv) into compact device buffers.
 *   - Supports both CUDA-aware MPI (passing device pointers directly to MPI_Isend /
 *     MPI_Irecv) and host-staged MPI (async D2H -> MPI -> async H2D) selected at
 *     runtime via --cuda-aware-mpi.
 */

#include "backend.hpp"
#include <cuda_runtime.h>
#include <vector>

namespace fw {

// Defined in cuda_kernels.cu
struct CudaContext {
    int nx, ny, stride, rows;
    std::size_t n_cells;
    bool cuda_aware_mpi;
    real_t *d_h, *d_hu, *d_hv;
    real_t *d_hn, *d_hun, *d_hvn;
    real_t *d_z, *d_rain;
    real_t *d_dmax, *d_hzmax, *d_arrival;
    real_t *d_block_max;
    int max_blocks;
    std::vector<real_t> h_block_max;
    real_t *d_send_top, *d_send_bot, *d_recv_top, *d_recv_bot;
    real_t *d_send_left, *d_send_right, *d_recv_left, *d_recv_right;
    std::vector<real_t> h_send_top, h_send_bot, h_recv_top, h_recv_bot;
    std::vector<real_t> h_send_left, h_send_right, h_recv_left, h_recv_right;
    cudaStream_t stream_interior;
    cudaStream_t stream_halo;
};

__global__ void k_pack_rows(const real_t* __restrict__ h,
                            const real_t* __restrict__ hu,
                            const real_t* __restrict__ hv,
                            real_t* __restrict__ top_buf,
                            real_t* __restrict__ bot_buf,
                            int ny, int stride) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= stride) return;
    top_buf[i] = h[1 * stride + i];
    top_buf[stride + i] = hu[1 * stride + i];
    top_buf[2 * stride + i] = hv[1 * stride + i];

    bot_buf[i] = h[ny * stride + i];
    bot_buf[stride + i] = hu[ny * stride + i];
    bot_buf[2 * stride + i] = hv[ny * stride + i];
}

__global__ void k_unpack_rows(real_t* __restrict__ h,
                              real_t* __restrict__ hu,
                              real_t* __restrict__ hv,
                              const real_t* __restrict__ top_buf,
                              const real_t* __restrict__ bot_buf,
                              int ny, int stride, bool has_top, bool has_bot) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= stride) return;
    if (has_top) {
        h[i] = top_buf[i];
        hu[i] = top_buf[stride + i];
        hv[i] = top_buf[2 * stride + i];
    }
    if (has_bot) {
        const int off = (ny + 1) * stride + i;
        h[off] = bot_buf[i];
        hu[off] = bot_buf[stride + i];
        hv[off] = bot_buf[2 * stride + i];
    }
}

__global__ void k_pack_cols(const real_t* __restrict__ h,
                            const real_t* __restrict__ hu,
                            const real_t* __restrict__ hv,
                            real_t* __restrict__ left_buf,
                            real_t* __restrict__ right_buf,
                            int nx, int stride, int rows) {
    const int j = blockIdx.x * blockDim.x + threadIdx.x;
    if (j >= rows) return;
    left_buf[j] = h[j * stride + 1];
    left_buf[rows + j] = hu[j * stride + 1];
    left_buf[2 * rows + j] = hv[j * stride + 1];

    right_buf[j] = h[j * stride + nx];
    right_buf[rows + j] = hu[j * stride + nx];
    right_buf[2 * rows + j] = hv[j * stride + nx];
}

__global__ void k_unpack_cols(real_t* __restrict__ h,
                              real_t* __restrict__ hu,
                              real_t* __restrict__ hv,
                              const real_t* __restrict__ left_buf,
                              const real_t* __restrict__ right_buf,
                              int nx, int stride, int rows,
                              bool has_left, bool has_right) {
    const int j = blockIdx.x * blockDim.x + threadIdx.x;
    if (j >= rows) return;
    if (has_left) {
        h[j * stride] = left_buf[j];
        hu[j * stride] = left_buf[rows + j];
        hv[j * stride] = left_buf[2 * rows + j];
    }
    if (has_right) {
        h[j * stride + nx + 1] = right_buf[j];
        hu[j * stride + nx + 1] = right_buf[rows + j];
        hv[j * stride + nx + 1] = right_buf[2 * rows + j];
    }
}

void cuda_begin_halo(CudaContext* ctx, const MpiDecomp& decomp,
                     std::vector<MPI_Request>& reqs) {
#if FW_HAS_MPI
    k_pack_rows<<<(ctx->stride + 255) / 256, 256, 0, ctx->stream_halo>>>(
        ctx->d_h, ctx->d_hu, ctx->d_hv,
        ctx->d_send_top, ctx->d_send_bot, ctx->ny, ctx->stride);
    k_pack_cols<<<(ctx->rows + 255) / 256, 256, 0, ctx->stream_halo>>>(
        ctx->d_h, ctx->d_hu, ctx->d_hv,
        ctx->d_send_left, ctx->d_send_right, ctx->nx, ctx->stride, ctx->rows);

    const int row_len = 3 * ctx->stride;
    const int col_len = 3 * ctx->rows;

    if (!ctx->cuda_aware_mpi) {
        cudaMemcpyAsync(ctx->h_send_top.data(), ctx->d_send_top, row_len * sizeof(real_t),
                        cudaMemcpyDeviceToHost, ctx->stream_halo);
        cudaMemcpyAsync(ctx->h_send_bot.data(), ctx->d_send_bot, row_len * sizeof(real_t),
                        cudaMemcpyDeviceToHost, ctx->stream_halo);
        cudaMemcpyAsync(ctx->h_send_left.data(), ctx->d_send_left, col_len * sizeof(real_t),
                        cudaMemcpyDeviceToHost, ctx->stream_halo);
        cudaMemcpyAsync(ctx->h_send_right.data(), ctx->d_send_right, col_len * sizeof(real_t),
                        cudaMemcpyDeviceToHost, ctx->stream_halo);
    }
    cudaStreamSynchronize(ctx->stream_halo);

#ifdef FW_USE_FLOAT
    const MPI_Datatype dt = MPI_FLOAT;
#else
    const MPI_Datatype dt = MPI_DOUBLE;
#endif

    void* st = ctx->cuda_aware_mpi ? static_cast<void*>(ctx->d_send_top) : ctx->h_send_top.data();
    void* sb = ctx->cuda_aware_mpi ? static_cast<void*>(ctx->d_send_bot) : ctx->h_send_bot.data();
    void* rt = ctx->cuda_aware_mpi ? static_cast<void*>(ctx->d_recv_top) : ctx->h_recv_top.data();
    void* rb = ctx->cuda_aware_mpi ? static_cast<void*>(ctx->d_recv_bot) : ctx->h_recv_bot.data();

    void* sl = ctx->cuda_aware_mpi ? static_cast<void*>(ctx->d_send_left) : ctx->h_send_left.data();
    void* sr = ctx->cuda_aware_mpi ? static_cast<void*>(ctx->d_send_right) : ctx->h_send_right.data();
    void* rl = ctx->cuda_aware_mpi ? static_cast<void*>(ctx->d_recv_left) : ctx->h_recv_left.data();
    void* rr = ctx->cuda_aware_mpi ? static_cast<void*>(ctx->d_recv_right) : ctx->h_recv_right.data();

    reqs.clear();
    auto post = [&](const void* sbuf, int count, int dst, int tag_s,
                    void* rbuf, int src, int tag_r) {
        if (src >= 0) {
            MPI_Request r;
            MPI_CHECK(MPI_Irecv(rbuf, count, dt, src, tag_r, decomp.cart_comm, &r));
            reqs.push_back(r);
        }
        if (dst >= 0) {
            MPI_Request r;
            MPI_CHECK(MPI_Isend(sbuf, count, dt, dst, tag_s, decomp.cart_comm, &r));
            reqs.push_back(r);
        }
    };

    post(sb, row_len, decomp.nbr_bot, 200, rt, decomp.nbr_top, 200);
    post(st, row_len, decomp.nbr_top, 201, rb, decomp.nbr_bot, 201);
    post(sr, col_len, decomp.nbr_right, 202, rl, decomp.nbr_left, 202);
    post(sl, col_len, decomp.nbr_left, 203, rr, decomp.nbr_right, 203);
#else
    (void)ctx; (void)decomp; (void)reqs;
#endif
}

void cuda_end_halo(CudaContext* ctx, const MpiDecomp& decomp,
                   std::vector<MPI_Request>& reqs) {
#if FW_HAS_MPI
    if (!reqs.empty()) {
        MPI_CHECK(MPI_Waitall(static_cast<int>(reqs.size()), reqs.data(), MPI_STATUSES_IGNORE));
    }

    const int row_len = 3 * ctx->stride;
    const int col_len = 3 * ctx->rows;

    if (!ctx->cuda_aware_mpi) {
        if (decomp.nbr_top >= 0)
            cudaMemcpyAsync(ctx->d_recv_top, ctx->h_recv_top.data(), row_len * sizeof(real_t),
                            cudaMemcpyHostToDevice, ctx->stream_halo);
        if (decomp.nbr_bot >= 0)
            cudaMemcpyAsync(ctx->d_recv_bot, ctx->h_recv_bot.data(), row_len * sizeof(real_t),
                            cudaMemcpyHostToDevice, ctx->stream_halo);
        if (decomp.nbr_left >= 0)
            cudaMemcpyAsync(ctx->d_recv_left, ctx->h_recv_left.data(), col_len * sizeof(real_t),
                            cudaMemcpyHostToDevice, ctx->stream_halo);
        if (decomp.nbr_right >= 0)
            cudaMemcpyAsync(ctx->d_recv_right, ctx->h_recv_right.data(), col_len * sizeof(real_t),
                            cudaMemcpyHostToDevice, ctx->stream_halo);
    }

    k_unpack_rows<<<(ctx->stride + 255) / 256, 256, 0, ctx->stream_halo>>>(
        ctx->d_h, ctx->d_hu, ctx->d_hv,
        ctx->d_recv_top, ctx->d_recv_bot, ctx->ny, ctx->stride,
        decomp.nbr_top >= 0, decomp.nbr_bot >= 0);
    k_unpack_cols<<<(ctx->rows + 255) / 256, 256, 0, ctx->stream_halo>>>(
        ctx->d_h, ctx->d_hu, ctx->d_hv,
        ctx->d_recv_left, ctx->d_recv_right, ctx->nx, ctx->stride, ctx->rows,
        decomp.nbr_left >= 0, decomp.nbr_right >= 0);
#else
    (void)ctx; (void)decomp; (void)reqs;
#endif
}

} // namespace fw
