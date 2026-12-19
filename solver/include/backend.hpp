#pragma once

#include "grid.hpp"
#include "halo.hpp"
#include "timers.hpp"
#include <string>
#include <vector>

namespace fw {

enum class BackendType {
    Serial,
    OpenMP,
    MPI,
    Hybrid,
    CUDA,
    MPICUDA
};

BackendType parse_backend(const std::string& name);
std::string backend_name(BackendType b);

/**
 * Spatial IDW + temporal linear interpolation for station rainfall records.
 * CSV schema: station,lon,lat,time_min,mm_per_h (or x,y in grid metres).
 */
class RainfallField {
public:
    void load_csv(const std::string& path, double dem_origin_x, double dem_origin_y,
                  double dx, int j0, int j1, int i0, int i1, double idw_power = 2.0,
                  bool use_openmp = false);

    // Evaluate rain rate (m/s) at time_s into GridState::rain (interior cells)
    void evaluate(double time_s, GridState& g, bool use_openmp = false) const;

    // Direct access for unit tests / CUDA upload
    int num_stations() const { return n_stations_; }
    const std::vector<double>& times_s() const { return times_s_; }
    const std::vector<real_t>& weights() const { return weights_; }
    const std::vector<real_t>& rates_ms() const { return rates_ms_; }
    std::vector<real_t> interpolated_station_rates(double time_s) const;

private:
    int n_stations_ = 0;
    int local_ny_ = 0;
    int local_nx_ = 0;
    std::vector<double> times_s_;
    std::vector<real_t> rates_ms_; // [n_times * n_stations]
    std::vector<real_t> weights_;  // [n_stations * local_ny * local_nx]
};

struct Village {
    std::string name;
    double lon = 0.0;
    double lat = 0.0;
    long population = 0;
    int row = 0;
    int col = 0;
};

struct RiskThresholds {
    double low = 0.1;
    double moderate = 0.5;
    double high = 1.0;
    double severe = 2.0;
    double hazard_upgrade = 1.0;
};

struct VillageRisk {
    std::string name;
    double lon = 0.0;
    double lat = 0.0;
    long population = 0;
    double max_depth_m = 0.0;
    double hazard = 0.0;
    double arrival_min = -1.0; // < 0 means never flooded
    std::string level = "NONE";
};

std::string classify_level(double depth_m, double hazard, const RiskThresholds& th);

std::vector<Village> load_villages_csv(const std::string& path,
                                       double origin_x, double origin_y,
                                       double dx, int ny, int nx,
                                       const std::string& proj_hint = "");

std::vector<VillageRisk> classify_villages(const std::vector<real_t>& dmax_global,
                                           const std::vector<real_t>& hzmax_global,
                                           const std::vector<real_t>& arrival_global,
                                           int ny, int nx,
                                           const std::vector<Village>& villages,
                                           const RiskThresholds& th);

void write_villages_json(const std::string& path, const std::vector<VillageRisk>& results);

// CUDA backend API (implemented in cuda_kernels.cu & cuda_halo.cu when FW_HAS_CUDA=1)
struct CudaContext;

CudaContext* cuda_create_context(const GridState& g, const MpiDecomp& decomp,
                                 int gpu_id, bool cuda_aware_mpi);
void cuda_destroy_context(CudaContext* ctx);
void cuda_upload_rain(CudaContext* ctx, const GridState& g);
double cuda_max_speed(CudaContext* ctx, real_t eps_dry, PhaseTimers& timers);
void cuda_step_overlap(CudaContext* ctx, const MpiDecomp& decomp,
                       real_t dt, real_t dx, real_t manning, real_t eps_dry,
                       double t_min, real_t arrival_depth_m,
                       double inflow_m3s, const std::vector<InflowCell>& inflow_cells,
                       PhaseTimers& timers);
void cuda_download_state(CudaContext* ctx, GridState& g);
double cuda_max_depth(CudaContext* ctx);

} // namespace fw
