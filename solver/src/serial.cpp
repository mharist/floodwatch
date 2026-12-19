/*
 * Serial Reference Backend (solver/src/serial.cpp)
 *
 * Parallel strategy:
 *   Single-threaded, deterministic reference implementation of the 2D Shallow Water
 *   Equations (SWE) using a 5-point finite-volume stencil, Rusanov Riemann solver,
 *   Audusse hydrostatic reconstruction, and semi-implicit Manning bed friction.
 *   Serves as the correctness baseline for cross-backend equivalence tests.
 */

#include "swe_kernels.hpp"
#include <algorithm>
#include <cassert>
#include <cmath>

namespace fw {

real_t serial_max_speed(const GridState& g, real_t eps_dry) {
    real_t vmax = static_cast<real_t>(0);
    for (int j = 1; j <= g.ny; ++j) {
        for (int i = 1; i <= g.nx; ++i) {
            const std::size_t c = g.idx(j, i);
            const real_t hc = g.h[c];
            assert(hc >= static_cast<real_t>(0) && "Negative depth detected");
            assert(!std::isnan(hc) && !std::isinf(hc) && "NaN/Inf depth detected");
            if (hc > eps_dry) {
                const real_t u = std::abs(g.hu[c]) / hc;
                const real_t v = std::abs(g.hv[c]) / hc;
                const real_t wave = std::sqrt(GRAV * hc);
                const real_t s = std::max(u, v) + wave;
                if (s > vmax) vmax = s;
            }
        }
    }
    return vmax;
}

void serial_step_range(GridState& g, int j_begin, int j_end, int i_begin, int i_end,
                       real_t dt, real_t dx, real_t manning, real_t eps_dry) {
    const int jb = std::max(1, j_begin);
    const int je = std::min(g.ny, j_end);
    const int ib = std::max(1, i_begin);
    const int ie = std::min(g.nx, i_end);

    for (int j = jb; j <= je; ++j) {
        for (int i = ib; i <= ie; ++i) {
            update_cell(g, g, j, i, dt, dx, manning, eps_dry);
        }
    }
}

void serial_step(GridState& g, real_t dt, real_t dx, real_t manning, real_t eps_dry) {
    serial_step_range(g, 1, g.ny, 1, g.nx, dt, dx, manning, eps_dry);
}

void serial_update_diagnostics(GridState& g, double t_min, real_t arrival_depth_m) {
    const real_t t_m = static_cast<real_t>(t_min);
    const real_t eps = static_cast<real_t>(1.0e-3);
    for (int j = 1; j <= g.ny; ++j) {
        for (int i = 1; i <= g.nx; ++i) {
            const std::size_t c = g.idx(j, i);
            const real_t hc = g.h[c];
            if (hc > g.dmax[c]) g.dmax[c] = hc;
            if (hc > eps) {
                const real_t sp = std::hypot(g.hu[c], g.hv[c]) / hc;
                const real_t hz = hc * sp;
                if (hz > g.hzmax[c]) g.hzmax[c] = hz;
            }
            if (g.arrival_min[c] < static_cast<real_t>(0) && hc > arrival_depth_m) {
                g.arrival_min[c] = t_m;
            }
        }
    }
}

} // namespace fw
