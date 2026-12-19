#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace fw {

#ifdef FW_USE_FLOAT
using real_t = float;
#else
using real_t = double;
#endif

constexpr real_t GRAV = static_cast<real_t>(9.81);
constexpr real_t EPS_DRY = static_cast<real_t>(1.0e-4);

struct InflowCell {
    int global_row = 0;
    int global_col = 0;
};

struct InflowPoint {
    double time_s = 0.0;
    double discharge_m3s = 0.0;
};

struct SimConfig {
    double horizon_s = 21600.0;
    double cfl = 0.4;
    double dt_max = 30.0;
    double manning_n = 0.035;
    double eps_dry = 1.0e-4;
    double snapshot_interval_s = 3600.0;
    double rain_refresh_s = 900.0;
    double checkpoint_interval_s = 7200.0;
    double arrival_depth_m = 0.1;
    double idw_power = 2.0;
    double dx = 90.0;
    int nx = 0;
    int ny = 0;
    int threads = 0; // 0 = default OpenMP
    int gpus = 1;
    bool cuda_aware_mpi = false;
    bool resume_checkpoint = false;
    std::string backend = "serial";
    std::string job_dir = "results/default";
    std::string dem_bin = "data/dem.bin";
    std::string dem_meta = "data/dem_meta.json";
    std::string rainfall_csv = "data/rainfall.csv";
    std::string villages_csv = "data/villages.csv";
    std::string inflow_csv = "";
    std::vector<InflowCell> inflow_cells;
};

/**
 * Struct-of-Arrays (SoA) subdomain grid with a 1-cell ghost halo around
 * all four edges. Row-major indexing: idx(j, i) = j * stride + i,
 * where interior cells are j in [1, ny], i in [1, nx].
 */
struct GridState {
    int nx = 0;     // interior width
    int ny = 0;     // interior height
    int stride = 0; // nx + 2
    int rows = 0;   // ny + 2

    std::vector<real_t> h, hu, hv;
    std::vector<real_t> hn, hun, hvn;
    std::vector<real_t> z;
    std::vector<real_t> rain;
    std::vector<real_t> dmax;
    std::vector<real_t> hzmax;
    std::vector<real_t> arrival_min;

    void allocate(int local_ny, int local_nx) {
        ny = local_ny;
        nx = local_nx;
        stride = nx + 2;
        rows = ny + 2;
        const std::size_t n = static_cast<std::size_t>(stride) * static_cast<std::size_t>(rows);
        h.assign(n, static_cast<real_t>(0));
        hu.assign(n, static_cast<real_t>(0));
        hv.assign(n, static_cast<real_t>(0));
        hn.assign(n, static_cast<real_t>(0));
        hun.assign(n, static_cast<real_t>(0));
        hvn.assign(n, static_cast<real_t>(0));
        z.assign(n, static_cast<real_t>(0));
        rain.assign(n, static_cast<real_t>(0));
        dmax.assign(n, static_cast<real_t>(0));
        hzmax.assign(n, static_cast<real_t>(0));
        arrival_min.assign(n, static_cast<real_t>(-1));
    }

    inline std::size_t idx(int j, int i) const {
        return static_cast<std::size_t>(j) * static_cast<std::size_t>(stride) +
               static_cast<std::size_t>(i);
    }

    inline std::size_t total_cells() const {
        return static_cast<std::size_t>(stride) * static_cast<std::size_t>(rows);
    }

    void swap_buffers() {
        h.swap(hn);
        hu.swap(hun);
        hv.swap(hvn);
    }
};

} // namespace fw
