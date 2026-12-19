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

// 4. Cross-backend equivalence: Serial vs OpenMP agree within 1e-9
void test_serial_vs_openmp() {
    const int ny = 60, nx = 60;
    const real_t dx = 90.0;

    GridState gs, go;
    gs.allocate(ny, nx);
    go.allocate(ny, nx);

    for (int j = 0; j < gs.rows; ++j) {
        for (int i = 0; i < gs.stride; ++i) {
            const real_t z = static_cast<real_t>(0.02 * ((i - 30) * (i - 30) + (j - 30) * (j - 30)));
            gs.z[gs.idx(j, i)] = z;
            go.z[go.idx(j, i)] = z;
            if (j >= 1 && j <= ny && i >= 1 && i <= nx) {
                const real_t r = static_cast<real_t>(30.0 / 3.6e6);
                gs.rain[gs.idx(j, i)] = r;
                go.rain[go.idx(j, i)] = r;
            }
        }
    }

    MpiDecomp d;
    d.init(ny, nx, false);

    for (int step = 0; step < 50; ++step) {
        d.apply_outflow_bc(gs);
        d.apply_outflow_bc(go);
        const real_t vs = serial_max_speed(gs, EPS_DRY);
        const real_t vo = openmp_max_speed(go, EPS_DRY);
        CHECK(std::abs(vs - vo) < 1e-12);

        const real_t dt = static_cast<real_t>(d.global_min_dt(vs, dx, 0.4, 30.0));
        serial_step(gs, dt, dx, 0.035, EPS_DRY);
        openmp_step(go, dt, dx, 0.035, EPS_DRY);
        gs.swap_buffers();
        go.swap_buffers();
    }

    double max_diff = 0.0;
    for (int j = 1; j <= ny; ++j) {
        for (int i = 1; i <= nx; ++i) {
            const double diff = std::abs(static_cast<double>(gs.h[gs.idx(j, i)]) -
                                         static_cast<double>(go.h[go.idx(j, i)]));
            if (diff > max_diff) max_diff = diff;
        }
    }
    std::printf("[PASS] serial_vs_openmp: max |h_serial - h_omp| = %.3e (< 1e-9)\n", max_diff);
    CHECK(max_diff < 1e-9);
}

// 5. Halo / subdomain scatter & gather test with a known linear field
void test_scatter_gather_linear_field() {
    const int ny = 32, nx = 48;
    std::vector<real_t> global_f(static_cast<std::size_t>(ny) * nx);
    for (int j = 0; j < ny; ++j) {
        for (int i = 0; i < nx; ++i) {
            global_f[static_cast<std::size_t>(j) * nx + i] = static_cast<real_t>(3.0 * j + 1.5 * i + 7.0);
        }
    }

    MpiDecomp d;
    d.init(ny, nx, false);

    GridState g;
    g.allocate(d.local_ny, d.local_nx);
    d.scatter_field(global_f, g.h);
    d.apply_outflow_bc(g);
    auto gathered = d.gather_to_root(g.h, g.stride, g.ny, g.nx);

    double max_err = 0.0;
    for (std::size_t k = 0; k < global_f.size(); ++k) {
        max_err = std::max(max_err, std::abs(static_cast<double>(gathered[k] - global_f[k])));
    }
    std::printf("[PASS] scatter_gather_linear_field: max_err = %.3e\n", max_err);
    CHECK(max_err < 1e-12);
}

int main() {
    test_serial_vs_openmp();
    test_scatter_gather_linear_field();
    return 0;
}
