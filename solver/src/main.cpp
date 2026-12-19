/*
 * FloodWatch Solver Entry Point (solver/src/main.cpp)
 *
 * Orchestrates:
 *   - CLI flag parsing & backend selection (--backend serial|openmp|mpi|hybrid|cuda|mpicuda)
 *   - DEM binary + metadata loading, 2D MPI Cartesian decomposition
 *   - Rainfall IDW + temporal interpolation, optional inflow hydrograph
 *   - Time integration loop with CFL global dt reduction, non-blocking halo
 *     overlap, periodic checkpointing, hourly binary snapshots, and final
 *     max_depth / arrival_min / villages.json / meta.json output on rank 0.
 */

#include "backend.hpp"
#include "grid.hpp"
#include "halo.hpp"
#include "io.hpp"
#include "swe_kernels.hpp"
#include "timers.hpp"

#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

#if FW_HAS_OPENMP
#include <omp.h>
#endif

namespace fs = std::filesystem;

namespace fw {

BackendType parse_backend(const std::string& name) {
    if (name == "serial") return BackendType::Serial;
    if (name == "openmp") return BackendType::OpenMP;
    if (name == "mpi") return BackendType::MPI;
    if (name == "hybrid" || name == "mpi+openmp") return BackendType::Hybrid;
    if (name == "cuda") return BackendType::CUDA;
    if (name == "mpicuda" || name == "mpi+cuda") return BackendType::MPICUDA;
    throw std::runtime_error("Unknown backend: " + name);
}

std::string backend_name(BackendType b) {
    switch (b) {
        case BackendType::Serial: return "serial";
        case BackendType::OpenMP: return "openmp";
        case BackendType::MPI: return "mpi";
        case BackendType::Hybrid: return "hybrid";
        case BackendType::CUDA: return "cuda";
        case BackendType::MPICUDA: return "mpicuda";
    }
    return "serial";
}

namespace {

std::vector<InflowCell> parse_inflow_cells(const std::string& spec) {
    std::vector<InflowCell> out;
    if (spec.empty()) return out;
    std::istringstream ss(spec);
    std::string tok;
    while (std::getline(ss, tok, ';')) {
        auto comma = tok.find(',');
        if (comma == std::string::npos) continue;
        InflowCell c;
        c.global_row = std::stoi(tok.substr(0, comma));
        c.global_col = std::stoi(tok.substr(comma + 1));
        out.push_back(c);
    }
    return out;
}

void write_progress_json(const std::string& path, double progress, double wall_s, int step) {
    std::ofstream ofs(path);
    if (!ofs) return;
    ofs << "{\"progress\":" << progress << ",\"wall_s\":" << wall_s
        << ",\"steps\":" << step << "}\n";
}

void write_meta_json(const std::string& path, const SimConfig& cfg, const DemMeta& meta,
                     const PhaseTimers& timers, int ranks, int threads, int steps,
                     double mass_error_rel, std::uint64_t hash_val) {
    std::ofstream ofs(path);
    if (!ofs) throw std::runtime_error("Cannot write meta.json: " + path);
    ofs << "{\n"
        << "  \"backend\": \"" << cfg.backend << "\",\n"
        << "  \"ranks\": " << ranks << ",\n"
        << "  \"threads\": " << threads << ",\n"
        << "  \"nx\": " << meta.nx << ",\n"
        << "  \"ny\": " << meta.ny << ",\n"
        << "  \"dx\": " << meta.dx << ",\n"
        << "  \"horizon_s\": " << cfg.horizon_s << ",\n"
        << "  \"cfl\": " << cfg.cfl << ",\n"
        << "  \"manning_n\": " << cfg.manning_n << ",\n"
        << "  \"precision\": \"" << (sizeof(real_t) == 4 ? "float32" : "float64") << "\",\n"
        << "  \"steps\": " << steps << ",\n"
        << "  \"mass_error_rel\": " << mass_error_rel << ",\n"
        << "  \"dmax_hash\": \"" << std::hex << hash_val << std::dec << "\",\n"
        << "  \"runtime_s\": " << timers.total << ",\n"
        << "  \"timings\": " << timers.to_json() << "\n"
        << "}\n";
}

SimConfig parse_args(int argc, char** argv) {
    SimConfig cfg;
    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        auto next_val = [&](const std::string& flag) -> std::string {
            if (i + 1 >= argc) throw std::runtime_error("Missing value for " + flag);
            return argv[++i];
        };
        if (a == "--backend") cfg.backend = next_val(a);
        else if (a == "--job-dir") cfg.job_dir = next_val(a);
        else if (a == "--dem-bin") cfg.dem_bin = next_val(a);
        else if (a == "--dem-meta") cfg.dem_meta = next_val(a);
        else if (a == "--rainfall") cfg.rainfall_csv = next_val(a);
        else if (a == "--villages") cfg.villages_csv = next_val(a);
        else if (a == "--inflow") cfg.inflow_csv = next_val(a);
        else if (a == "--inflow-cells") cfg.inflow_cells = parse_inflow_cells(next_val(a));
        else if (a == "--horizon") cfg.horizon_s = std::stod(next_val(a));
        else if (a == "--cfl") cfg.cfl = std::stod(next_val(a));
        else if (a == "--dt-max") cfg.dt_max = std::stod(next_val(a));
        else if (a == "--manning") cfg.manning_n = std::stod(next_val(a));
        else if (a == "--snapshot-interval") cfg.snapshot_interval_s = std::stod(next_val(a));
        else if (a == "--checkpoint-interval") cfg.checkpoint_interval_s = std::stod(next_val(a));
        else if (a == "--threads") cfg.threads = std::stoi(next_val(a));
        else if (a == "--gpus") cfg.gpus = std::stoi(next_val(a));
        else if (a == "--cuda-aware-mpi") cfg.cuda_aware_mpi = true;
        else if (a == "--resume") cfg.resume_checkpoint = true;
        else if (a == "--help") {
            std::cout << "Usage: floodwatch_solver --backend serial|openmp|mpi|hybrid|cuda|mpicuda "
                      << "--job-dir <dir> --dem-bin <path> --dem-meta <path> "
                      << "--rainfall <csv> --villages <csv> [options]\n";
            std::exit(0);
        }
    }
    return cfg;
}

} // namespace

} // namespace fw

int main(int argc, char** argv) {
    using namespace fw;
    SimConfig cfg;
    try {
        cfg = parse_args(argc, argv);
    } catch (const std::exception& e) {
        std::cerr << "Argument error: " << e.what() << "\n";
        return 1;
    }

    BackendType btype;
    try {
        btype = parse_backend(cfg.backend);
    } catch (const std::exception& e) {
        std::cerr << e.what() << "\n";
        return 1;
    }

    const bool use_mpi = (btype == BackendType::MPI || btype == BackendType::Hybrid ||
                          btype == BackendType::MPICUDA);
    const bool use_omp = (btype == BackendType::OpenMP || btype == BackendType::Hybrid);
    const bool use_cuda = (btype == BackendType::CUDA || btype == BackendType::MPICUDA);

#if !FW_HAS_MPI
    if (use_mpi) {
        std::cerr << "Backend '" << cfg.backend << "' requested, but FloodWatch was built without MPI.\n";
        return 2;
    }
#endif
#if !FW_HAS_CUDA
    if (use_cuda) {
        std::cerr << "Backend '" << cfg.backend << "' requested, but FloodWatch was built without CUDA.\n";
        return 2;
    }
#endif

    MpiEnv mpi_env(argc, argv, use_mpi);

    int active_threads = 1;
#if FW_HAS_OPENMP
    if (use_omp) {
        if (cfg.threads > 0) omp_set_num_threads(cfg.threads);
        active_threads = omp_get_max_threads();
    } else {
        omp_set_num_threads(1);
    }
#endif

    PhaseTimers timers;
    const auto wall_start = std::chrono::steady_clock::now();

    try {
        DemMeta meta = load_dem_meta(cfg.dem_meta);
        cfg.dx = meta.dx;
        cfg.nx = meta.nx;
        cfg.ny = meta.ny;

        MpiDecomp decomp;
        decomp.init(meta.ny, meta.nx, use_mpi);

        if (decomp.rank == 0) {
            fs::create_directories(cfg.job_dir);
        }
#if FW_HAS_MPI
        if (use_mpi) MPI_CHECK(MPI_Barrier(decomp.cart_comm));
#endif

        GridState g;
        g.allocate(decomp.local_ny, decomp.local_nx);

        RainfallField rain_field;
        std::vector<InflowPoint> inflow_pts;
        std::vector<Village> villages;

        {
            ScopedTimer t(timers.preprocess);
            std::vector<real_t> z_global = load_dem_bin(cfg.dem_bin, meta);
            decomp.scatter_field(z_global, g.z);
            decomp.apply_outflow_bc_z(g);

            rain_field.load_csv(cfg.rainfall_csv, meta.origin_x, meta.origin_y, meta.dx,
                                decomp.j0, decomp.j1, decomp.i0, decomp.i1,
                                cfg.idw_power, use_omp);
            inflow_pts = load_inflow_csv(cfg.inflow_csv);
            if (decomp.rank == 0 && !cfg.villages_csv.empty()) {
                villages = load_villages_csv(cfg.villages_csv, meta.origin_x, meta.origin_y,
                                             meta.dx, meta.ny, meta.nx, meta.crs);
            }
        }

        double t_s = 0.0;
        int snap_k = 0;
        int step_count = 0;
        double next_snap = cfg.snapshot_interval_s;
        double next_ckpt = (cfg.checkpoint_interval_s > 0.0) ? cfg.checkpoint_interval_s : 1e18;
        int last_rain_bin = -1;

        const std::string ckpt_path = cfg.job_dir + "/ckpt_rank" + std::to_string(decomp.rank) + ".bin";
        if (cfg.resume_checkpoint && fs::exists(ckpt_path)) {
            if (load_checkpoint(ckpt_path, t_s, snap_k, step_count, g)) {
                next_snap = (snap_k + 1) * cfg.snapshot_interval_s;
                next_ckpt = t_s + cfg.checkpoint_interval_s;
            }
        }

        CudaContext* cuda_ctx = nullptr;
        (void)cuda_ctx;
        if (use_cuda) {
#if FW_HAS_CUDA
            cuda_ctx = cuda_create_context(g, decomp, 0, cfg.cuda_aware_mpi);
#endif
        }

        HaloBuffers hb;
        double total_rain_vol = 0.0;
        double total_inflow_vol = 0.0;
        const double cell_area = cfg.dx * cfg.dx;

        while (t_s < cfg.horizon_s) {
            const int rain_bin = static_cast<int>(t_s / cfg.rain_refresh_s);
            if (rain_bin != last_rain_bin) {
                rain_field.evaluate(t_s, g, use_omp);
#if FW_HAS_CUDA
                if (use_cuda) cuda_upload_rain(cuda_ctx, g);
#endif
                last_rain_bin = rain_bin;
            }

            const double inflow_q = eval_inflow(inflow_pts, t_s);

            double local_vmax = 0.0;
            if (use_cuda) {
#if FW_HAS_CUDA
                local_vmax = cuda_max_speed(cuda_ctx, static_cast<real_t>(cfg.eps_dry), timers);
#endif
            } else {
                ScopedTimer t(timers.reduce);
                local_vmax = use_omp
                    ? static_cast<double>(openmp_max_speed(g, static_cast<real_t>(cfg.eps_dry)))
                    : static_cast<double>(serial_max_speed(g, static_cast<real_t>(cfg.eps_dry)));
            }

            double dt = 0.0;
            {
                ScopedTimer t(timers.reduce);
                dt = decomp.global_min_dt(local_vmax, cfg.dx, cfg.cfl, cfg.dt_max);
                dt = std::min(dt, cfg.horizon_s - t_s);
            }

            // Track local rainfall volume added in this step
            double local_rain_rate_sum = 0.0;
            for (int j = 1; j <= g.ny; ++j) {
                for (int i = 1; i <= g.nx; ++i) {
                    local_rain_rate_sum += static_cast<double>(g.rain[g.idx(j, i)]);
                }
            }
            total_rain_vol += local_rain_rate_sum * cell_area * dt;
            total_inflow_vol += (decomp.rank == 0 ? inflow_q * dt : 0.0);

            if (use_cuda) {
#if FW_HAS_CUDA
                cuda_step_overlap(cuda_ctx, decomp,
                                  static_cast<real_t>(dt), static_cast<real_t>(cfg.dx),
                                  static_cast<real_t>(cfg.manning_n), static_cast<real_t>(cfg.eps_dry),
                                  (t_s + dt) / 60.0, static_cast<real_t>(cfg.arrival_depth_m),
                                  inflow_q, cfg.inflow_cells, timers);
#endif
            } else if (use_mpi) {
                // Non-blocking MPI halo exchange overlapped with interior stencil compute
                {
                    ScopedTimer t(timers.halo);
                    decomp.apply_outflow_bc(g);
                    decomp.apply_inflow_bc(g, inflow_q, cfg.dx, cfg.inflow_cells);
                    decomp.begin_halo_exchange(g, hb);
                }
                {
                    ScopedTimer t(timers.compute);
                    if (g.ny > 2 && g.nx > 2) {
                        if (use_omp) {
                            openmp_step_range(g, 2, g.ny - 1, 2, g.nx - 1,
                                              static_cast<real_t>(dt), static_cast<real_t>(cfg.dx),
                                              static_cast<real_t>(cfg.manning_n), static_cast<real_t>(cfg.eps_dry));
                        } else {
                            serial_step_range(g, 2, g.ny - 1, 2, g.nx - 1,
                                              static_cast<real_t>(dt), static_cast<real_t>(cfg.dx),
                                              static_cast<real_t>(cfg.manning_n), static_cast<real_t>(cfg.eps_dry));
                        }
                    }
                }
                {
                    ScopedTimer t(timers.halo);
                    decomp.end_halo_exchange(g, hb);
                }
                {
                    ScopedTimer t(timers.compute);
                    auto step_strip = [&](int jb, int je, int ib, int ie) {
                        if (jb > je || ib > ie) return;
                        if (use_omp) {
                            openmp_step_range(g, jb, je, ib, ie,
                                              static_cast<real_t>(dt), static_cast<real_t>(cfg.dx),
                                              static_cast<real_t>(cfg.manning_n), static_cast<real_t>(cfg.eps_dry));
                        } else {
                            serial_step_range(g, jb, je, ib, ie,
                                              static_cast<real_t>(dt), static_cast<real_t>(cfg.dx),
                                              static_cast<real_t>(cfg.manning_n), static_cast<real_t>(cfg.eps_dry));
                        }
                    };
                    step_strip(1, 1, 1, g.nx);
                    if (g.ny > 1) step_strip(g.ny, g.ny, 1, g.nx);
                    if (g.ny > 2) {
                        step_strip(2, g.ny - 1, 1, 1);
                        if (g.nx > 1) step_strip(2, g.ny - 1, g.nx, g.nx);
                    }
                    g.swap_buffers();
                    if (use_omp) {
                        openmp_update_diagnostics(g, (t_s + dt) / 60.0, static_cast<real_t>(cfg.arrival_depth_m));
                    } else {
                        serial_update_diagnostics(g, (t_s + dt) / 60.0, static_cast<real_t>(cfg.arrival_depth_m));
                    }
                }
            } else {
                // Single-rank Serial or OpenMP
                decomp.apply_outflow_bc(g);
                decomp.apply_inflow_bc(g, inflow_q, cfg.dx, cfg.inflow_cells);
                ScopedTimer t(timers.compute);
                if (use_omp) {
                    openmp_step(g, static_cast<real_t>(dt), static_cast<real_t>(cfg.dx),
                                static_cast<real_t>(cfg.manning_n), static_cast<real_t>(cfg.eps_dry));
                    g.swap_buffers();
                    openmp_update_diagnostics(g, (t_s + dt) / 60.0, static_cast<real_t>(cfg.arrival_depth_m));
                } else {
                    serial_step(g, static_cast<real_t>(dt), static_cast<real_t>(cfg.dx),
                                static_cast<real_t>(cfg.manning_n), static_cast<real_t>(cfg.eps_dry));
                    g.swap_buffers();
                    serial_update_diagnostics(g, (t_s + dt) / 60.0, static_cast<real_t>(cfg.arrival_depth_m));
                }
            }

            t_s += dt;
            ++step_count;

            if (t_s >= next_snap - 1e-9) {
                ScopedTimer t(timers.io);
#if FW_HAS_CUDA
                if (use_cuda) cuda_download_state(cuda_ctx, g);
#endif
                std::vector<real_t> full_h = decomp.gather_to_root(g.h, g.stride, g.ny, g.nx);
                if (decomp.rank == 0) {
                    ++snap_k;
                    char fname[64];
                    std::snprintf(fname, sizeof(fname), "/depth_h%02d.bin", snap_k);
                    write_float32_bin(cfg.job_dir + fname, full_h);
                    const double wall_now = std::chrono::duration<double>(
                        std::chrono::steady_clock::now() - wall_start).count();
                    write_progress_json(cfg.job_dir + "/progress.json",
                                        t_s / cfg.horizon_s, wall_now, step_count);
                }
                next_snap += cfg.snapshot_interval_s;
            }

            if (t_s >= next_ckpt - 1e-9) {
                ScopedTimer t(timers.io);
#if FW_HAS_CUDA
                if (use_cuda) cuda_download_state(cuda_ctx, g);
#endif
                save_checkpoint(ckpt_path, t_s, snap_k, step_count, g);
                next_ckpt += cfg.checkpoint_interval_s;
            }
        }

        // Final gather and output
        {
            ScopedTimer t(timers.io);
#if FW_HAS_CUDA
            if (use_cuda) {
                cuda_download_state(cuda_ctx, g);
                cuda_destroy_context(cuda_ctx);
                cuda_ctx = nullptr;
            }
#endif
            double local_water_vol = 0.0;
            for (int j = 1; j <= g.ny; ++j) {
                for (int i = 1; i <= g.nx; ++i) {
                    local_water_vol += static_cast<double>(g.h[g.idx(j, i)]) * cell_area;
                }
            }
            const double global_water_vol = decomp.global_sum(local_water_vol);
            const double global_rain_vol = decomp.global_sum(total_rain_vol);
            const double expected_vol = global_rain_vol + total_inflow_vol;
            const double mass_err = (expected_vol > 1e-6)
                ? std::abs(global_water_vol - expected_vol) / expected_vol
                : 0.0;

            std::vector<real_t> d_full = decomp.gather_to_root(g.dmax, g.stride, g.ny, g.nx);
            std::vector<real_t> hz_full = decomp.gather_to_root(g.hzmax, g.stride, g.ny, g.nx);
            std::vector<real_t> arr_full = decomp.gather_to_root(g.arrival_min, g.stride, g.ny, g.nx);

            if (decomp.rank == 0) {
                write_float32_bin(cfg.job_dir + "/max_depth.bin", d_full);
                write_float32_bin(cfg.job_dir + "/arrival.bin", arr_full);

                if (!villages.empty()) {
                    RiskThresholds th;
                    auto ranked = classify_villages(d_full, hz_full, arr_full,
                                                    meta.ny, meta.nx, villages, th);
                    write_villages_json(cfg.job_dir + "/villages.json", ranked);
                }

                timers.total = std::chrono::duration<double>(
                    std::chrono::steady_clock::now() - wall_start).count();
                const std::uint64_t hash_val = fnv1a_hash(d_full);
                write_meta_json(cfg.job_dir + "/meta.json", cfg, meta, timers,
                                decomp.size, active_threads, step_count, mass_err, hash_val);
                timers.print_table(cfg.backend, decomp.size, active_threads);

                std::ofstream done_f(cfg.job_dir + "/DONE");
                done_f << "ok\n";
            }
        }
    } catch (const std::exception& e) {
        std::cerr << "Solver fatal error: " << e.what() << "\n";
        return 1;
    }

    return 0;
}
