#pragma once

#include "grid.hpp"
#include <stdexcept>
#include <string>
#include <vector>

#if FW_HAS_MPI
#include <mpi.h>
#define MPI_CHECK(call)                                                      \
    do {                                                                     \
        int err__ = (call);                                                  \
        if (err__ != MPI_SUCCESS) {                                          \
            char buf__[MPI_MAX_ERROR_STRING];                                \
            int len__ = 0;                                                   \
            MPI_Error_string(err__, buf__, &len__);                          \
            throw std::runtime_error(std::string("MPI error: ") + buf__);    \
        }                                                                    \
    } while (0)
#endif

namespace fw {

/**
 * RAII wrapper for MPI initialization/finalization.
 * Requests MPI_THREAD_FUNNELED so hybrid MPI+OpenMP works safely.
 */
class MpiEnv {
public:
    MpiEnv(int& argc, char**& argv, bool want_mpi) : active_(false) {
#if FW_HAS_MPI
        if (want_mpi) {
            int initialized = 0;
            MPI_CHECK(MPI_Initialized(&initialized));
            if (!initialized) {
                int provided = 0;
                MPI_CHECK(MPI_Init_thread(&argc, &argv, MPI_THREAD_FUNNELED, &provided));
                owns_init_ = true;
            }
            active_ = true;
        }
#else
        (void)argc;
        (void)argv;
        (void)want_mpi;
#endif
    }

    ~MpiEnv() {
#if FW_HAS_MPI
        if (owns_init_) {
            int finalized = 0;
            MPI_Finalized(&finalized);
            if (!finalized) {
                MPI_Finalize();
            }
        }
#endif
    }

    MpiEnv(const MpiEnv&) = delete;
    MpiEnv& operator=(const MpiEnv&) = delete;

    bool active() const { return active_; }

private:
    bool active_ = false;
    bool owns_init_ = false;
};

struct HaloBuffers {
    std::vector<real_t> send_top, send_bot, recv_top, recv_bot;
    std::vector<real_t> send_left, send_right, recv_left, recv_right;
#if FW_HAS_MPI
    std::vector<MPI_Request> reqs;
#endif
    bool active = false;
};

/**
 * 2D Cartesian domain decomposition with blocking and non-blocking halo
 * exchange, open outflow boundary conditions, and optional inflow hydrograph.
 */
class MpiDecomp {
public:
    int rank = 0;
    int size = 1;
    int dims[2] = {1, 1};
    int coords[2] = {0, 0};
    int global_ny = 0;
    int global_nx = 0;
    int j0 = 0, j1 = 0; // global row range [j0, j1)
    int i0 = 0, i1 = 0; // global col range [i0, i1)
    int local_ny = 0;
    int local_nx = 0;

    int nbr_top = -1;   // j - 1
    int nbr_bot = -1;   // j + 1
    int nbr_left = -1;  // i - 1
    int nbr_right = -1; // i + 1

#if FW_HAS_MPI
    MPI_Comm cart_comm = MPI_COMM_NULL;
#endif

    MpiDecomp() = default;
    ~MpiDecomp();

    MpiDecomp(const MpiDecomp&) = delete;
    MpiDecomp& operator=(const MpiDecomp&) = delete;

    void init(int ny, int nx, bool use_mpi);

    // Scatter a global row-major (ny x nx) array into a local GridState field
    void scatter_field(const std::vector<real_t>& global_arr, std::vector<real_t>& local_arr) const;

    // Blocking halo exchange for a single field (rows then cols)
    void exchange_single(std::vector<real_t>& arr, int stride, int rows) const;
    void exchange_halos(GridState& g) const;

    // Non-blocking halo exchange for overlap of interior compute & communication
    void begin_halo_exchange(GridState& g, HaloBuffers& hb) const;
    void end_halo_exchange(GridState& g, HaloBuffers& hb) const;

    // Zero-gradient outflow on physical domain boundaries
    void apply_outflow_bc(GridState& g) const;
    void apply_outflow_bc_z(GridState& g) const;

    // Optional upstream inflow hydrograph applied to configured global cells
    void apply_inflow_bc(GridState& g, double discharge_m3s, double dx,
                         const std::vector<InflowCell>& cells) const;

    // Global CFL dt reduction: MPI_Allreduce(MIN)
    double global_min_dt(double local_vmax, double dx, double cfl, double dt_max) const;

    // Global sum across all ranks (for mass conservation checks)
    double global_sum(double local_val) const;

    // Gather interior subdomain cells to rank 0 as a global (ny x nx) vector
    std::vector<real_t> gather_to_root(const std::vector<real_t>& local_arr,
                                       int stride, int ny, int nx) const;
};

} // namespace fw
