/*
 * MPI 2D Cartesian Domain Decomposition & Halo Exchange (solver/src/mpi_decomp.cpp)
 *
 * Parallel strategy:
 *   - Uses MPI_Dims_create + MPI_Cart_create(periods=false, reorder=true) to split
 *     the global (ny x nx) terrain grid into balanced rectangular subdomains.
 *   - Supports both blocking MPI_Sendrecv and non-blocking MPI_Isend / MPI_Irecv
 *     (begin_halo_exchange / end_halo_exchange) so interior cells [2..ny-1, 2..nx-1]
 *     can be computed while boundary halos are in flight.
 *   - Global CFL time step is reduced via MPI_Allreduce(MPI_MIN).
 *   - Compiles cleanly to a single-rank no-op when FW_HAS_MPI == 0.
 */

#include "halo.hpp"
#include <algorithm>
#include <cmath>
#include <cstring>

namespace fw {

namespace {

#if FW_HAS_MPI
inline MPI_Datatype mpi_real_type() {
#ifdef FW_USE_FLOAT
    return MPI_FLOAT;
#else
    return MPI_DOUBLE;
#endif
}
#endif

#if FW_HAS_MPI
void split_1d(int total, int parts, int coord, int& start, int& end) {
    const int base = total / parts;
    const int rem = total % parts;
    start = coord * base + std::min(coord, rem);
    end = start + base + (coord < rem ? 1 : 0);
}
#endif

} // namespace

MpiDecomp::~MpiDecomp() {
#if FW_HAS_MPI
    if (cart_comm != MPI_COMM_NULL) {
        int finalized = 0;
        MPI_Finalized(&finalized);
        if (!finalized) {
            MPI_Comm_free(&cart_comm);
        }
        cart_comm = MPI_COMM_NULL;
    }
#endif
}

void MpiDecomp::init(int ny, int nx, bool use_mpi) {
    global_ny = ny;
    global_nx = nx;

#if FW_HAS_MPI
    if (use_mpi) {
        MPI_CHECK(MPI_Comm_size(MPI_COMM_WORLD, &size));
        dims[0] = 0;
        dims[1] = 0;
        MPI_CHECK(MPI_Dims_create(size, 2, dims));
        int periods[2] = {0, 0};
        MPI_CHECK(MPI_Cart_create(MPI_COMM_WORLD, 2, dims, periods, 1, &cart_comm));
        MPI_CHECK(MPI_Comm_rank(cart_comm, &rank));
        MPI_CHECK(MPI_Cart_coords(cart_comm, rank, 2, coords));
        MPI_CHECK(MPI_Cart_shift(cart_comm, 0, 1, &nbr_top, &nbr_bot));
        MPI_CHECK(MPI_Cart_shift(cart_comm, 1, 1, &nbr_left, &nbr_right));
        split_1d(ny, dims[0], coords[0], j0, j1);
        split_1d(nx, dims[1], coords[1], i0, i1);
        local_ny = j1 - j0;
        local_nx = i1 - i0;
        return;
    }
#else
    (void)use_mpi;
#endif

    rank = 0;
    size = 1;
    dims[0] = 1;
    dims[1] = 1;
    coords[0] = 0;
    coords[1] = 0;
    nbr_top = -1;
    nbr_bot = -1;
    nbr_left = -1;
    nbr_right = -1;
    j0 = 0;
    j1 = ny;
    i0 = 0;
    i1 = nx;
    local_ny = ny;
    local_nx = nx;
}

void MpiDecomp::scatter_field(const std::vector<real_t>& global_arr,
                              std::vector<real_t>& local_arr) const {
    const int stride = local_nx + 2;
    for (int j = 0; j < local_ny; ++j) {
        const std::size_t src_off = static_cast<std::size_t>(j0 + j) * global_nx + i0;
        const std::size_t dst_off = static_cast<std::size_t>(j + 1) * stride + 1;
        std::copy_n(global_arr.data() + src_off, local_nx, local_arr.data() + dst_off);
    }
}

void MpiDecomp::exchange_single(std::vector<real_t>& arr, int stride, int rows) const {
#if FW_HAS_MPI
    if (cart_comm == MPI_COMM_NULL || size <= 1) return;

    const MPI_Datatype dt = mpi_real_type();
    const int ny = rows - 2;
    const int nx = stride - 2;

    // 1. Exchange top & bottom rows (contiguous)
    std::vector<real_t> s_top(stride), s_bot(stride), r_top(stride), r_bot(stride);
    std::copy_n(&arr[1 * stride], stride, s_top.data());
    std::copy_n(&arr[ny * stride], stride, s_bot.data());

    MPI_CHECK(MPI_Sendrecv(s_bot.data(), stride, dt, nbr_bot, 10,
                           r_top.data(), stride, dt, nbr_top, 10,
                           cart_comm, MPI_STATUS_IGNORE));
    MPI_CHECK(MPI_Sendrecv(s_top.data(), stride, dt, nbr_top, 11,
                           r_bot.data(), stride, dt, nbr_bot, 11,
                           cart_comm, MPI_STATUS_IGNORE));

    if (nbr_top != MPI_PROC_NULL) std::copy_n(r_top.data(), stride, &arr[0]);
    if (nbr_bot != MPI_PROC_NULL) std::copy_n(r_bot.data(), stride, &arr[(ny + 1) * stride]);

    // 2. Exchange left & right columns (pack full height including ghost rows)
    std::vector<real_t> s_left(rows), s_right(rows), r_left(rows), r_right(rows);
    for (int j = 0; j < rows; ++j) {
        s_left[j] = arr[j * stride + 1];
        s_right[j] = arr[j * stride + nx];
    }

    MPI_CHECK(MPI_Sendrecv(s_right.data(), rows, dt, nbr_right, 20,
                           r_left.data(), rows, dt, nbr_left, 20,
                           cart_comm, MPI_STATUS_IGNORE));
    MPI_CHECK(MPI_Sendrecv(s_left.data(), rows, dt, nbr_left, 21,
                           r_right.data(), rows, dt, nbr_right, 21,
                           cart_comm, MPI_STATUS_IGNORE));

    if (nbr_left != MPI_PROC_NULL) {
        for (int j = 0; j < rows; ++j) arr[j * stride + 0] = r_left[j];
    }
    if (nbr_right != MPI_PROC_NULL) {
        for (int j = 0; j < rows; ++j) arr[j * stride + nx + 1] = r_right[j];
    }
#else
    (void)arr;
    (void)stride;
    (void)rows;
#endif
}

void MpiDecomp::exchange_halos(GridState& g) const {
    exchange_single(g.h, g.stride, g.rows);
    exchange_single(g.hu, g.stride, g.rows);
    exchange_single(g.hv, g.stride, g.rows);
}

void MpiDecomp::begin_halo_exchange(GridState& g, HaloBuffers& hb) const {
#if FW_HAS_MPI
    if (cart_comm == MPI_COMM_NULL || size <= 1) {
        hb.active = false;
        return;
    }

    const int ny = g.ny;
    const int nx = g.nx;
    const int stride = g.stride;
    const int rows = g.rows;
    const MPI_Datatype dt = mpi_real_type();

    // Pack 3 fields (h, hu, hv) into contiguous edge buffers for 1 round of Isend/Irecv
    const int row_len = 3 * stride;
    const int col_len = 3 * rows;

    hb.send_top.resize(row_len);
    hb.send_bot.resize(row_len);
    hb.recv_top.resize(row_len);
    hb.recv_bot.resize(row_len);

    hb.send_left.resize(col_len);
    hb.send_right.resize(col_len);
    hb.recv_left.resize(col_len);
    hb.recv_right.resize(col_len);

    auto pack_row = [&](int j, std::vector<real_t>& dst) {
        std::copy_n(&g.h[j * stride], stride, dst.data());
        std::copy_n(&g.hu[j * stride], stride, dst.data() + stride);
        std::copy_n(&g.hv[j * stride], stride, dst.data() + 2 * stride);
    };
    pack_row(1, hb.send_top);
    pack_row(ny, hb.send_bot);

    for (int j = 0; j < rows; ++j) {
        hb.send_left[j] = g.h[j * stride + 1];
        hb.send_left[rows + j] = g.hu[j * stride + 1];
        hb.send_left[2 * rows + j] = g.hv[j * stride + 1];

        hb.send_right[j] = g.h[j * stride + nx];
        hb.send_right[rows + j] = g.hu[j * stride + nx];
        hb.send_right[2 * rows + j] = g.hv[j * stride + nx];
    }

    hb.reqs.clear();
    hb.reqs.reserve(8);

    auto post = [&](const void* sbuf, int count, int dst, int tag_s,
                    void* rbuf, int src, int tag_r) {
        if (src != MPI_PROC_NULL) {
            MPI_Request r;
            MPI_CHECK(MPI_Irecv(rbuf, count, dt, src, tag_r, cart_comm, &r));
            hb.reqs.push_back(r);
        }
        if (dst != MPI_PROC_NULL) {
            MPI_Request r;
            MPI_CHECK(MPI_Isend(sbuf, count, dt, dst, tag_s, cart_comm, &r));
            hb.reqs.push_back(r);
        }
    };

    post(hb.send_bot.data(), row_len, nbr_bot, 100, hb.recv_top.data(), nbr_top, 100);
    post(hb.send_top.data(), row_len, nbr_top, 101, hb.recv_bot.data(), nbr_bot, 101);
    post(hb.send_right.data(), col_len, nbr_right, 102, hb.recv_left.data(), nbr_left, 102);
    post(hb.send_left.data(), col_len, nbr_left, 103, hb.recv_right.data(), nbr_right, 103);

    hb.active = true;
#else
    (void)g;
    hb.active = false;
#endif
}

void MpiDecomp::end_halo_exchange(GridState& g, HaloBuffers& hb) const {
#if FW_HAS_MPI
    if (!hb.active) return;
    if (!hb.reqs.empty()) {
        MPI_CHECK(MPI_Waitall(static_cast<int>(hb.reqs.size()), hb.reqs.data(), MPI_STATUSES_IGNORE));
    }

    const int ny = g.ny;
    const int nx = g.nx;
    const int stride = g.stride;
    const int rows = g.rows;

    auto unpack_row = [&](int j, const std::vector<real_t>& src) {
        std::copy_n(src.data(), stride, &g.h[j * stride]);
        std::copy_n(src.data() + stride, stride, &g.hu[j * stride]);
        std::copy_n(src.data() + 2 * stride, stride, &g.hv[j * stride]);
    };

    if (nbr_top != MPI_PROC_NULL) unpack_row(0, hb.recv_top);
    if (nbr_bot != MPI_PROC_NULL) unpack_row(ny + 1, hb.recv_bot);

    if (nbr_left != MPI_PROC_NULL) {
        for (int j = 0; j < rows; ++j) {
            g.h[j * stride + 0] = hb.recv_left[j];
            g.hu[j * stride + 0] = hb.recv_left[rows + j];
            g.hv[j * stride + 0] = hb.recv_left[2 * rows + j];
        }
    }
    if (nbr_right != MPI_PROC_NULL) {
        for (int j = 0; j < rows; ++j) {
            g.h[j * stride + nx + 1] = hb.recv_right[j];
            g.hu[j * stride + nx + 1] = hb.recv_right[rows + j];
            g.hv[j * stride + nx + 1] = hb.recv_right[2 * rows + j];
        }
    }

    // Re-sync corner ghosts if both row & col neighbours exist
    if (nbr_top != MPI_PROC_NULL && nbr_left != MPI_PROC_NULL) {
        g.h[0] = hb.recv_top[0];
        g.hu[0] = hb.recv_top[stride];
        g.hv[0] = hb.recv_top[2 * stride];
    }
    if (nbr_top != MPI_PROC_NULL && nbr_right != MPI_PROC_NULL) {
        g.h[nx + 1] = hb.recv_top[nx + 1];
        g.hu[nx + 1] = hb.recv_top[stride + nx + 1];
        g.hv[nx + 1] = hb.recv_top[2 * stride + nx + 1];
    }
    if (nbr_bot != MPI_PROC_NULL && nbr_left != MPI_PROC_NULL) {
        const int row_off = (ny + 1) * stride;
        g.h[row_off] = hb.recv_bot[0];
        g.hu[row_off] = hb.recv_bot[stride];
        g.hv[row_off] = hb.recv_bot[2 * stride];
    }
    if (nbr_bot != MPI_PROC_NULL && nbr_right != MPI_PROC_NULL) {
        const int row_off = (ny + 1) * stride;
        g.h[row_off + nx + 1] = hb.recv_bot[nx + 1];
        g.hu[row_off + nx + 1] = hb.recv_bot[stride + nx + 1];
        g.hv[row_off + nx + 1] = hb.recv_bot[2 * stride + nx + 1];
    }

    hb.active = false;
#else
    (void)g;
    (void)hb;
#endif
}

void MpiDecomp::apply_outflow_bc(GridState& g) const {
    const int s = g.stride;
    const int ny = g.ny;
    const int nx = g.nx;

    auto apply = [&](std::vector<real_t>& a) {
        if (nbr_top < 0) {
            for (int i = 0; i < s; ++i) a[0 * s + i] = a[1 * s + i];
        }
        if (nbr_bot < 0) {
            for (int i = 0; i < s; ++i) a[(ny + 1) * s + i] = a[ny * s + i];
        }
        if (nbr_left < 0) {
            for (int j = 0; j < g.rows; ++j) a[j * s + 0] = a[j * s + 1];
        }
        if (nbr_right < 0) {
            for (int j = 0; j < g.rows; ++j) a[j * s + nx + 1] = a[j * s + nx];
        }
    };

    apply(g.h);
    apply(g.hu);
    apply(g.hv);
}

void MpiDecomp::apply_outflow_bc_z(GridState& g) const {
    exchange_single(g.z, g.stride, g.rows);
    const int s = g.stride;
    const int ny = g.ny;
    const int nx = g.nx;
    if (nbr_top < 0) {
        for (int i = 0; i < s; ++i) g.z[0 * s + i] = g.z[1 * s + i];
    }
    if (nbr_bot < 0) {
        for (int i = 0; i < s; ++i) g.z[(ny + 1) * s + i] = g.z[ny * s + i];
    }
    if (nbr_left < 0) {
        for (int j = 0; j < g.rows; ++j) g.z[j * s + 0] = g.z[j * s + 1];
    }
    if (nbr_right < 0) {
        for (int j = 0; j < g.rows; ++j) g.z[j * s + nx + 1] = g.z[j * s + nx];
    }
}

void MpiDecomp::apply_inflow_bc(GridState& g, double discharge_m3s, double dx,
                                const std::vector<InflowCell>& cells) const {
    if (discharge_m3s <= 0.0 || cells.empty()) return;
    // Distribute total discharge equally across configured upstream cells
    const double per_cell_q = discharge_m3s / static_cast<double>(cells.size());
    // Convert discharge (m3/s) into local rain-equivalent depth rate or direct momentum/depth
    // Here we inject depth rate per second via rain-like flux at the upstream cell
    // and set unit discharge qx = Q / dx into the basin.
    const real_t q_unit = static_cast<real_t>(per_cell_q / dx);
    for (const auto& cell : cells) {
        if (cell.global_row >= j0 && cell.global_row < j1 &&
            cell.global_col >= i0 && cell.global_col < i1) {
            const int lj = (cell.global_row - j0) + 1;
            const int li = (cell.global_col - i0) + 1;
            const std::size_t c = g.idx(lj, li);
            const real_t h_add = static_cast<real_t>(std::max(0.05, std::sqrt(per_cell_q / (dx * std::sqrt(GRAV)))));
            if (g.h[c] < h_add) g.h[c] = h_add;
            g.hu[c] = q_unit;
        }
    }
}

double MpiDecomp::global_min_dt(double local_vmax, double dx, double cfl, double dt_max) const {
    double local_dt = (local_vmax > 0.0) ? (cfl * dx / local_vmax) : dt_max;
    local_dt = std::min(local_dt, dt_max);
#if FW_HAS_MPI
    if (cart_comm != MPI_COMM_NULL && size > 1) {
        double global_dt = dt_max;
        MPI_CHECK(MPI_Allreduce(&local_dt, &global_dt, 1, MPI_DOUBLE, MPI_MIN, cart_comm));
        return global_dt;
    }
#endif
    return local_dt;
}

double MpiDecomp::global_sum(double local_val) const {
#if FW_HAS_MPI
    if (cart_comm != MPI_COMM_NULL && size > 1) {
        double out = 0.0;
        MPI_CHECK(MPI_Allreduce(&local_val, &out, 1, MPI_DOUBLE, MPI_SUM, cart_comm));
        return out;
    }
#endif
    return local_val;
}

std::vector<real_t> MpiDecomp::gather_to_root(const std::vector<real_t>& local_arr,
                                              int stride, int ny, int nx) const {
    std::vector<real_t> tile(static_cast<std::size_t>(ny) * nx);
    for (int j = 0; j < ny; ++j) {
        std::copy_n(&local_arr[static_cast<std::size_t>(j + 1) * stride + 1], nx,
                    &tile[static_cast<std::size_t>(j) * nx]);
    }

#if FW_HAS_MPI
    if (cart_comm != MPI_COMM_NULL && size > 1) {
        int meta[4] = {j0, j1, i0, i1};
        std::vector<int> all_meta;
        if (rank == 0) all_meta.resize(4 * size);
        MPI_CHECK(MPI_Gather(meta, 4, MPI_INT, all_meta.data(), 4, MPI_INT, 0, cart_comm));

        std::vector<int> counts, displs;
        std::vector<real_t> recv_buf;
        if (rank == 0) {
            counts.resize(size);
            displs.resize(size);
            int total = 0;
            for (int r = 0; r < size; ++r) {
                const int r_ny = all_meta[4 * r + 1] - all_meta[4 * r + 0];
                const int r_nx = all_meta[4 * r + 3] - all_meta[4 * r + 2];
                counts[r] = r_ny * r_nx;
                displs[r] = total;
                total += counts[r];
            }
            recv_buf.resize(total);
        }

        const MPI_Datatype dt = mpi_real_type();
        MPI_CHECK(MPI_Gatherv(tile.data(), static_cast<int>(tile.size()), dt,
                              recv_buf.data(), counts.data(), displs.data(), dt,
                              0, cart_comm));

        if (rank != 0) return {};

        std::vector<real_t> full(static_cast<std::size_t>(global_ny) * global_nx, static_cast<real_t>(0));
        for (int r = 0; r < size; ++r) {
            const int r_j0 = all_meta[4 * r + 0];
            const int r_j1 = all_meta[4 * r + 1];
            const int r_i0 = all_meta[4 * r + 2];
            const int r_i1 = all_meta[4 * r + 3];
            const int r_nx = r_i1 - r_i0;
            const real_t* src = recv_buf.data() + displs[r];
            for (int jj = r_j0; jj < r_j1; ++jj) {
                std::copy_n(src + static_cast<std::size_t>(jj - r_j0) * r_nx, r_nx,
                            &full[static_cast<std::size_t>(jj) * global_nx + r_i0]);
            }
        }
        return full;
    }
#endif

    return tile;
}

} // namespace fw
