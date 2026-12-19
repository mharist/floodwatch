/*
 * Rainfall Interpolation (solver/src/rainfall_interp.cpp)
 *
 * Parallel strategy:
 *   - Spatial Inverse Distance Weighting (IDW) weights W[k, j, i] are precomputed
 *     once per subdomain (optionally with OpenMP collapse(2)).
 *   - Temporal linear interpolation between station timestamps is evaluated every
 *     rain_refresh_s (e.g., 900 s), then summed over stations in parallel.
 *   - Handles missing/NaN entries in CSV by forward/backward filling per station.
 */

#include "backend.hpp"
#include <algorithm>
#include <cmath>
#include <fstream>
#include <map>
#include <set>
#include <sstream>
#include <stdexcept>

#if FW_HAS_OPENMP
#include <omp.h>
#endif

namespace fw {

namespace {

struct RawRainRow {
    std::string station;
    double x = 0.0;
    double y = 0.0;
    double time_min = 0.0;
    double mm_per_h = 0.0;
    bool valid = true;
};

} // namespace

void RainfallField::load_csv(const std::string& path, double dem_origin_x, double dem_origin_y,
                             double dx, int j0, int j1, int i0, int i1, double idw_power,
                             bool use_openmp) {
    local_ny_ = j1 - j0;
    local_nx_ = i1 - i0;

    std::ifstream ifs(path);
    if (!ifs) throw std::runtime_error("Cannot open rainfall CSV: " + path);

    std::string header;
    if (!std::getline(ifs, header)) {
        throw std::runtime_error("Empty rainfall CSV: " + path);
    }

    // Parse header columns: supports either (station,x,y,time_min,mm_per_h) or (station,lon,lat,time_min,mm_per_h)
    std::vector<std::string> cols;
    {
        std::istringstream hs(header);
        std::string col;
        while (std::getline(hs, col, ',')) {
            while (!col.empty() && (col.back() == '\r' || col.back() == ' ')) col.pop_back();
            cols.push_back(col);
        }
    }

    int idx_st = 0, idx_x = 1, idx_y = 2, idx_t = 3, idx_val = 4;
    bool is_lonlat = false;
    for (int k = 0; k < static_cast<int>(cols.size()); ++k) {
        if (cols[k] == "station") idx_st = k;
        else if (cols[k] == "x") { idx_x = k; is_lonlat = false; }
        else if (cols[k] == "lon") { idx_x = k; is_lonlat = true; }
        else if (cols[k] == "y") { idx_y = k; is_lonlat = false; }
        else if (cols[k] == "lat") { idx_y = k; is_lonlat = true; }
        else if (cols[k] == "time_min") idx_t = k;
        else if (cols[k] == "mm_per_h") idx_val = k;
    }

    std::vector<RawRainRow> rows;
    std::string line;
    while (std::getline(ifs, line)) {
        if (line.empty()) continue;
        std::vector<std::string> fields;
        std::istringstream ls(line);
        std::string f;
        while (std::getline(ls, f, ',')) {
            while (!f.empty() && (f.back() == '\r' || f.back() == ' ')) f.pop_back();
            fields.push_back(f);
        }
        if (static_cast<int>(fields.size()) <= std::max({idx_st, idx_x, idx_y, idx_t, idx_val})) continue;

        RawRainRow r;
        r.station = fields[idx_st];
        r.x = std::stod(fields[idx_x]);
        r.y = std::stod(fields[idx_y]);
        r.time_min = std::stod(fields[idx_t]);
        try {
            if (fields[idx_val].empty() || fields[idx_val] == "nan" || fields[idx_val] == "NaN") {
                r.valid = false;
            } else {
                r.mm_per_h = std::stod(fields[idx_val]);
                if (std::isnan(r.mm_per_h) || r.mm_per_h < 0.0) r.valid = false;
            }
        } catch (...) {
            r.valid = false;
        }
        rows.push_back(r);
    }

    if (rows.empty()) throw std::runtime_error("No valid rows in rainfall CSV: " + path);

    struct StationInfo {
        double x = 0.0;
        double y = 0.0;
    };
    std::map<std::string, StationInfo> st_map;
    std::set<double> time_set;
    for (const auto& r : rows) {
        if (st_map.find(r.station) == st_map.end()) {
            double gx = r.x;
            double gy = r.y;
            if (is_lonlat) {
                // Fallback equirectangular local metric offset if lon/lat passed directly without Python preprocess
                gx = dem_origin_x + (r.x - 73.0) * 92500.0;
                gy = dem_origin_y - (r.y - 33.7) * 111000.0;
            }
            st_map[r.station] = {gx, gy};
        }
        time_set.insert(r.time_min);
    }

    std::vector<std::string> st_names;
    std::vector<double> st_x, st_y;
    for (const auto& kv : st_map) {
        st_names.push_back(kv.first);
        st_x.push_back(kv.second.x);
        st_y.push_back(kv.second.y);
    }
    n_stations_ = static_cast<int>(st_names.size());

    times_s_.clear();
    std::map<double, int> time_idx;
    for (double tm : time_set) {
        time_idx[tm] = static_cast<int>(times_s_.size());
        times_s_.push_back(tm * 60.0);
    }
    const int n_times = static_cast<int>(times_s_.size());

    std::map<std::string, int> st_idx;
    for (int k = 0; k < n_stations_; ++k) st_idx[st_names[k]] = k;

    rates_ms_.assign(static_cast<std::size_t>(n_times) * n_stations_, static_cast<real_t>(-1));
    for (const auto& r : rows) {
        if (!r.valid) continue;
        const int ti = time_idx[r.time_min];
        const int si = st_idx[r.station];
        rates_ms_[static_cast<std::size_t>(ti) * n_stations_ + si] =
            static_cast<real_t>(r.mm_per_h / 3.6e6);
    }

    // Fill any missing/NaN gaps by forward then backward fill per station
    for (int s = 0; s < n_stations_; ++s) {
        real_t last = static_cast<real_t>(0);
        bool seen = false;
        for (int t = 0; t < n_times; ++t) {
            real_t& v = rates_ms_[static_cast<std::size_t>(t) * n_stations_ + s];
            if (v >= static_cast<real_t>(0)) { last = v; seen = true; }
            else if (seen) v = last;
        }
        last = static_cast<real_t>(0);
        seen = false;
        for (int t = n_times - 1; t >= 0; --t) {
            real_t& v = rates_ms_[static_cast<std::size_t>(t) * n_stations_ + s];
            if (v >= static_cast<real_t>(0)) { last = v; seen = true; }
            else v = seen ? last : static_cast<real_t>(0);
        }
    }

    // Precompute normalized IDW weights for this subdomain
    const std::size_t cell_count = static_cast<std::size_t>(local_ny_) * local_nx_;
    weights_.resize(static_cast<std::size_t>(n_stations_) * cell_count);
    const double half_exp = idw_power * 0.5;

#if FW_HAS_OPENMP
#pragma omp parallel for collapse(2) schedule(static) if(use_openmp)
#endif
    for (int lj = 0; lj < local_ny_; ++lj) {
        for (int li = 0; li < local_nx_; ++li) {
            const double cx = dem_origin_x + (i0 + li + 0.5) * dx;
            const double cy = dem_origin_y + (j0 + lj + 0.5) * dx;
            const std::size_t cell_idx = static_cast<std::size_t>(lj) * local_nx_ + li;

            double wsum = 0.0;
            bool exact_hit = false;
            int exact_k = -1;
            for (int k = 0; k < n_stations_; ++k) {
                const double ddx = cx - st_x[k];
                const double ddy = cy - st_y[k];
                const double dist2 = ddx * ddx + ddy * ddy;
                if (dist2 < 1.0e-6) {
                    exact_hit = true;
                    exact_k = k;
                    break;
                }
            }

            if (exact_hit) {
                for (int k = 0; k < n_stations_; ++k) {
                    weights_[static_cast<std::size_t>(k) * cell_count + cell_idx] =
                        (k == exact_k) ? static_cast<real_t>(1) : static_cast<real_t>(0);
                }
            } else {
                for (int k = 0; k < n_stations_; ++k) {
                    const double ddx = cx - st_x[k];
                    const double ddy = cy - st_y[k];
                    const double w = 1.0 / std::pow(ddx * ddx + ddy * ddy + 1.0, half_exp);
                    weights_[static_cast<std::size_t>(k) * cell_count + cell_idx] = static_cast<real_t>(w);
                    wsum += w;
                }
                const real_t inv = static_cast<real_t>(1.0 / wsum);
                for (int k = 0; k < n_stations_; ++k) {
                    weights_[static_cast<std::size_t>(k) * cell_count + cell_idx] *= inv;
                }
            }
        }
    }
    (void)use_openmp;
}

std::vector<real_t> RainfallField::interpolated_station_rates(double time_s) const {
    std::vector<real_t> r(n_stations_, static_cast<real_t>(0));
    if (times_s_.empty() || n_stations_ == 0) return r;

    if (time_s <= times_s_.front()) {
        std::copy_n(rates_ms_.data(), n_stations_, r.data());
        return r;
    }
    if (time_s >= times_s_.back()) {
        const std::size_t off = static_cast<std::size_t>(times_s_.size() - 1) * n_stations_;
        std::copy_n(rates_ms_.data() + off, n_stations_, r.data());
        return r;
    }

    auto it = std::upper_bound(times_s_.begin(), times_s_.end(), time_s);
    const std::size_t hi = static_cast<std::size_t>(it - times_s_.begin());
    const std::size_t lo = hi - 1;
    const double span = times_s_[hi] - times_s_[lo];
    const double w = (span > 0.0) ? ((time_s - times_s_[lo]) / span) : 0.0;

    for (int k = 0; k < n_stations_; ++k) {
        const double v0 = static_cast<double>(rates_ms_[lo * n_stations_ + k]);
        const double v1 = static_cast<double>(rates_ms_[hi * n_stations_ + k]);
        r[k] = static_cast<real_t>(v0 * (1.0 - w) + v1 * w);
    }
    return r;
}

void RainfallField::evaluate(double time_s, GridState& g, bool use_openmp) const {
    const std::vector<real_t> st_r = interpolated_station_rates(time_s);
    const std::size_t cell_count = static_cast<std::size_t>(local_ny_) * local_nx_;

#if FW_HAS_OPENMP
#pragma omp parallel for collapse(2) schedule(static) if(use_openmp)
#endif
    for (int lj = 0; lj < local_ny_; ++lj) {
        for (int li = 0; li < local_nx_; ++li) {
            const std::size_t cell_idx = static_cast<std::size_t>(lj) * local_nx_ + li;
            real_t sum = static_cast<real_t>(0);
            for (int k = 0; k < n_stations_; ++k) {
                sum += st_r[k] * weights_[static_cast<std::size_t>(k) * cell_count + cell_idx];
            }
            g.rain[g.idx(lj + 1, li + 1)] = sum;
        }
    }
    (void)use_openmp;
}

} // namespace fw
