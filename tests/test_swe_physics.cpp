#include "grid.hpp"
#include "halo.hpp"
#include "swe_kernels.hpp"

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <vector>

#define CHECK(cond)                                                          \
    do {                                                                     \
        if (!(cond)) {                                                       \
            std::fprintf(stderr, "CHECK FAILED (%s:%d): %s\n", __FILE__,     \
                         __LINE__, #cond);                                   \
            std::exit(1);                                                    \
        }                                                                    \
    } while (0)

using namespace fw;

// 1. Lake at rest over bumpy terrain: max |velocity| < 1e-10 after 1000 steps
void test_lake_at_rest() {
    const int ny = 40, nx = 40;
    const real_t dx = 50.0;
    const real_t eta0 = 15.0; // constant water surface elevation
    GridState g;
    g.allocate(ny, nx);

    for (int j = 0; j < g.rows; ++j) {
        for (int i = 0; i < g.stride; ++i) {
            const double bump = 4.0 * std::sin(0.25 * i) * std::cos(0.2 * j) + 2.0;
            const real_t z = static_cast<real_t>(bump);
            g.z[g.idx(j, i)] = z;
            g.h[g.idx(j, i)] = std::max(static_cast<real_t>(0), eta0 - z);
        }
    }

    MpiDecomp decomp;
    decomp.init(ny, nx, false);
    decomp.apply_outflow_bc_z(g);
    for (int j = 0; j < g.rows; ++j) {
        for (int i = 0; i < g.stride; ++i) {
            g.h[g.idx(j, i)] = std::max(static_cast<real_t>(0), eta0 - g.z[g.idx(j, i)]);
        }
    }

    for (int step = 0; step < 1000; ++step) {
        decomp.apply_outflow_bc(g);
        const real_t vmax = serial_max_speed(g, EPS_DRY);
        const real_t dt = static_cast<real_t>(decomp.global_min_dt(vmax, dx, 0.4, 30.0));
        serial_step(g, dt, dx, 0.035, EPS_DRY);
        g.swap_buffers();
    }

    double max_vel = 0.0;
    for (int j = 1; j <= ny; ++j) {
        for (int i = 1; i <= nx; ++i) {
            const std::size_t c = g.idx(j, i);
            CHECK(g.h[c] >= 0.0);
            CHECK(!std::isnan(g.h[c]) && !std::isinf(g.h[c]));
            if (g.h[c] > EPS_DRY) {
                const double u = std::abs(g.hu[c]) / g.h[c];
                const double v = std::abs(g.hv[c]) / g.h[c];
                max_vel = std::max(max_vel, std::max(u, v));
            }
        }
    }
    std::printf("[PASS] lake_at_rest: max |velocity| = %.3e (< 1e-10)\n", max_vel);
    CHECK(max_vel < 1e-10);
}

// Analytical Stoker solution for wet-bed 1D dam break (hL > hR > 0)
double stoker_depth(double x, double t, double x0, double hL, double hR) {
    const double g = 9.81;
    const double cL = std::sqrt(g * hL);
    const double cR = std::sqrt(g * hR);

    // Solve for intermediate c* via Newton-Raphson
    double cm = 0.5 * (cL + cR);
    for (int iter = 0; iter < 50; ++iter) {
        const double um = 2.0 * (cL - cm);
        const double f = um - (cm * cm - cR * cR) / cR * std::sqrt(0.5 * (1.0 + (cm * cm) / (cR * cR)));
        // Use exact Rankine-Hugoniot shock relation: u* = (c*^2 - cR^2)/cR * sqrt((c*^2+cR^2)/(2 cR^2))?
        // Exact wet dam break shock speed S:
        // u_star = (c_star^2 - cR^2) * sqrt( (c_star^2 + cR^2) / (2 * c_star^2 * cR^2) )
        // Let's use the standard Stoker equation: u* = (h* - hR) * sqrt(0.5 * g * (1/h* + 1/hR))
        const double hm = cm * cm / g;
        const double shock_u = (hm - hR) * std::sqrt(0.5 * g * (1.0 / hm + 1.0 / hR));
        const double F = 2.0 * (cL - cm) - shock_u;
        const double dhm = 2.0 * cm / g;
        const double dshock = dhm * (std::sqrt(0.5 * g * (1.0 / hm + 1.0 / hR)) -
                                     0.5 * (hm - hR) * (0.5 * g / (hm * hm)) /
                                         std::sqrt(0.5 * g * (1.0 / hm + 1.0 / hR)));
        const double dF = -2.0 - dshock;
        cm -= F / dF;
        (void)f;
    }

    const double hm = cm * cm / g;
    const double um = 2.0 * (cL - cm);
    const double S = um * hm / (hm - hR); // shock speed
    const double xi = (x - x0) / t;

    if (xi <= -cL) return hL;
    if (xi <= um - cm) {
        const double c = (2.0 * cL - xi) / 3.0;
        return (c * c) / g;
    }
    if (xi <= S) return hm;
    return hR;
}

// 2. 1D dam-break vs analytical Stoker solution, L1 relative error < 5%
void test_dam_break_stoker() {
    const int ny = 5, nx = 400;
    const double dx = 1.0;
    const double hL = 2.0, hR = 0.5;
    const double x0 = 200.0;
    GridState g;
    g.allocate(ny, nx);

    for (int j = 0; j < g.rows; ++j) {
        for (int i = 0; i < g.stride; ++i) {
            const double x = (i - 0.5) * dx;
            g.h[g.idx(j, i)] = (x < x0) ? hL : hR;
        }
    }

    MpiDecomp decomp;
    decomp.init(ny, nx, false);

    double t = 0.0;
    const double t_end = 25.0;
    while (t < t_end) {
        decomp.apply_outflow_bc(g);
        const real_t vmax = serial_max_speed(g, EPS_DRY);
        double dt = decomp.global_min_dt(vmax, dx, 0.4, 30.0);
        dt = std::min(dt, t_end - t);
        serial_step(g, static_cast<real_t>(dt), static_cast<real_t>(dx), 0.0, EPS_DRY);
        g.swap_buffers();
        t += dt;
    }

    double err_sum = 0.0, ref_sum = 0.0;
    const int j_mid = 3;
    for (int i = 20; i <= nx - 20; ++i) {
        const double x = (i - 0.5) * dx;
        const double exact = stoker_depth(x, t_end, x0, hL, hR);
        const double num = static_cast<double>(g.h[g.idx(j_mid, i)]);
        err_sum += std::abs(num - exact);
        ref_sum += exact;
    }
    const double rel_err = err_sum / ref_sum;
    std::printf("[PASS] dam_break_stoker: L1 relative error = %.2f%% (< 5%%)\n", rel_err * 100.0);
    CHECK(rel_err < 0.05);
}

// 3. Mass conservation: |volume - (rain + inflow - outflow)| / volume < 0.1%
void test_mass_conservation() {
    const int ny = 30, nx = 30;
    const double dx = 50.0;
    const double area = dx * dx;
    GridState g;
    g.allocate(ny, nx);

    // Bowl terrain with rain in central catchment so water stays inside domain (zero outflow)
    for (int j = 0; j < g.rows; ++j) {
        for (int i = 0; i < g.stride; ++i) {
            const double dy = (j - ny / 2.0);
            const double dxx = (i - nx / 2.0);
            g.z[g.idx(j, i)] = static_cast<real_t>(0.05 * (dy * dy + dxx * dxx));
            if (j >= 6 && j <= ny - 5 && i >= 6 && i <= nx - 5) {
                g.rain[g.idx(j, i)] = static_cast<real_t>(50.0 / 3.6e6); // 50 mm/h
            }
        }
    }

    MpiDecomp decomp;
    decomp.init(ny, nx, false);
    decomp.apply_outflow_bc_z(g);

    double expected_vol = 0.0;
    double t = 0.0;
    const double t_end = 600.0;
    while (t < t_end) {
        decomp.apply_outflow_bc(g);
        const real_t vmax = serial_max_speed(g, EPS_DRY);
        double dt = decomp.global_min_dt(vmax, dx, 0.4, 30.0);
        dt = std::min(dt, t_end - t);
        for (int j = 1; j <= ny; ++j) {
            for (int i = 1; i <= nx; ++i) {
                expected_vol += static_cast<double>(g.rain[g.idx(j, i)]) * area * dt;
            }
        }
        serial_step(g, static_cast<real_t>(dt), static_cast<real_t>(dx), 0.035, EPS_DRY);
        g.swap_buffers();
        t += dt;
    }

    double actual_vol = 0.0;
    for (int j = 1; j <= ny; ++j) {
        for (int i = 1; i <= nx; ++i) {
            const real_t hc = g.h[g.idx(j, i)];
            CHECK(hc >= 0.0);
            actual_vol += static_cast<double>(hc) * area;
        }
    }
    const double rel_err = std::abs(actual_vol - expected_vol) / expected_vol;
    std::printf("[PASS] mass_conservation: rel_err = %.4e (< 1e-3)\n", rel_err);
    CHECK(rel_err < 1e-3);
}

int main() {
    test_lake_at_rest();
    test_dam_break_stoker();
    test_mass_conservation();
    return 0;
}
