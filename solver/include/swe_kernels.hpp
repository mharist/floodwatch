#pragma once

#include "grid.hpp"
#include <algorithm>
#include <cmath>

namespace fw {

struct FaceFlux {
    real_t f0; // mass flux
    real_t f1; // normal momentum flux
    real_t f2; // tangential momentum flux
    real_t pL; // hydrostatic pressure correction for left cell
    real_t pR; // hydrostatic pressure correction for right cell
};

/**
 * Rusanov (local Lax-Friedrichs) numerical flux with Audusse hydrostatic
 * reconstruction for well-balanced bed-slope treatment and wet/dry fronts.
 */
inline FaceFlux rusanov_face(real_t hL, real_t qnL, real_t qtL, real_t zL,
                             real_t hR, real_t qnR, real_t qtR, real_t zR,
                             real_t eps_dry) {
    const real_t zero = static_cast<real_t>(0);
    const real_t half = static_cast<real_t>(0.5);

    const real_t unL = (hL > eps_dry) ? (qnL / hL) : zero;
    const real_t unR = (hR > eps_dry) ? (qnR / hR) : zero;
    const real_t utL = (hL > eps_dry) ? (qtL / hL) : zero;
    const real_t utR = (hR > eps_dry) ? (qtR / hR) : zero;

    const real_t zf = std::max(zL, zR);
    const real_t hl = std::max(zero, hL + zL - zf);
    const real_t hr = std::max(zero, hR + zR - zf);

    const real_t cL = std::sqrt(GRAV * hl);
    const real_t cR = std::sqrt(GRAV * hr);
    const real_t a = std::max(std::abs(unL) + cL, std::abs(unR) + cR);

    const real_t ql = hl * unL;
    const real_t qr = hr * unR;

    FaceFlux out{};
    out.f0 = half * (ql + qr) - half * a * (hr - hl);
    out.f1 = half * (ql * unL + half * GRAV * hl * hl +
                     qr * unR + half * GRAV * hr * hr) -
             half * a * (qr - ql);
    out.f2 = half * (hl * unL * utL + hr * unR * utR) -
             half * a * (hr * utR - hl * utL);
    out.pL = half * GRAV * (hL * hL - hl * hl);
    out.pR = half * GRAV * (hR * hR - hr * hr);
    return out;
}

/**
 * Single-cell finite-volume update (5-point stencil).
 * Purely gather-style: reads (j,i) and its 4 neighbours, writes only to (j,i).
 */
inline void update_cell(const GridState& g, GridState& out,
                        int j, int i, real_t dt, real_t dx,
                        real_t manning, real_t eps_dry) {
    const int s = g.stride;
    const std::size_t c = static_cast<std::size_t>(j) * s + i;
    const std::size_t e = c + 1;
    const std::size_t w = c - 1;
    const std::size_t n = c + s;
    const std::size_t so = c - s;

    const real_t hc = g.h[c], huc = g.hu[c], hvc = g.hv[c], zc = g.z[c];

    const FaceFlux fe = rusanov_face(hc, huc, hvc, zc, g.h[e], g.hu[e], g.hv[e], g.z[e], eps_dry);
    const FaceFlux fw = rusanov_face(g.h[w], g.hu[w], g.hv[w], g.z[w], hc, huc, hvc, zc, eps_dry);
    // y-faces: swap roles of hu and hv
    const FaceFlux fn = rusanov_face(hc, hvc, huc, zc, g.h[n], g.hv[n], g.hu[n], g.z[n], eps_dry);
    const FaceFlux fs = rusanov_face(g.h[so], g.hv[so], g.hu[so], g.z[so], hc, hvc, huc, zc, eps_dry);

    const real_t r = dt / dx;
    real_t h_new = hc - r * ((fe.f0 - fw.f0) + (fn.f0 - fs.f0)) + dt * g.rain[c];
    real_t qx = huc - r * ((fe.f1 + fe.pL) - (fw.f1 + fw.pR) + (fn.f2 - fs.f2));
    real_t qy = hvc - r * ((fn.f1 + fn.pL) - (fs.f1 + fs.pR) + (fe.f2 - fw.f2));

    if (h_new < eps_dry) {
        h_new = std::max(h_new, static_cast<real_t>(0));
        qx = static_cast<real_t>(0);
        qy = static_cast<real_t>(0);
    } else {
        const real_t speed = std::sqrt(qx * qx + qy * qy) / h_new;
        const real_t denom = static_cast<real_t>(1) +
            dt * GRAV * manning * manning * speed / std::pow(h_new, static_cast<real_t>(4.0 / 3.0));
        qx /= denom;
        qy /= denom;
    }

    out.hn[c] = h_new;
    out.hun[c] = qx;
    out.hvn[c] = qy;
}

// Serial backend kernels (solver/src/serial.cpp)
real_t serial_max_speed(const GridState& g, real_t eps_dry);
void serial_step_range(GridState& g, int j_begin, int j_end, int i_begin, int i_end,
                       real_t dt, real_t dx, real_t manning, real_t eps_dry);
void serial_step(GridState& g, real_t dt, real_t dx, real_t manning, real_t eps_dry);
void serial_update_diagnostics(GridState& g, double t_min, real_t arrival_depth_m);

// OpenMP backend kernels (solver/src/openmp.cpp)
real_t openmp_max_speed(const GridState& g, real_t eps_dry);
void openmp_step_range(GridState& g, int j_begin, int j_end, int i_begin, int i_end,
                       real_t dt, real_t dx, real_t manning, real_t eps_dry);
void openmp_step(GridState& g, real_t dt, real_t dx, real_t manning, real_t eps_dry);
void openmp_update_diagnostics(GridState& g, double t_min, real_t arrival_depth_m);

} // namespace fw
