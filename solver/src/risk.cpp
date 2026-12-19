/*
 * Village Risk Classifier (solver/src/risk.cpp)
 *
 * Maps villages to their grid cell (using precomputed row/col or projected
 * coordinates), evaluates a 3x3 neighbourhood for maximum depth, maximum
 * hazard (h * |v|), and earliest flood arrival time, classifies risk into
 * NONE / LOW / MODERATE / HIGH / SEVERE, and ranks villages by severity.
 */

#include "backend.hpp"
#include <algorithm>
#include <cmath>
#include <fstream>
#include <sstream>
#include <stdexcept>

namespace fw {

namespace {

int level_rank(const std::string& lvl) {
    if (lvl == "SEVERE") return 4;
    if (lvl == "HIGH") return 3;
    if (lvl == "MODERATE") return 2;
    if (lvl == "LOW") return 1;
    return 0;
}

std::string json_escape(const std::string& s) {
    std::string out;
    out.reserve(s.size());
    for (char c : s) {
        if (c == '"' || c == '\\') out.push_back('\\');
        out.push_back(c);
    }
    return out;
}

} // namespace

std::string classify_level(double depth_m, double hazard, const RiskThresholds& th) {
    std::string level = "NONE";
    if (depth_m >= th.severe) level = "SEVERE";
    else if (depth_m >= th.high) level = "HIGH";
    else if (depth_m >= th.moderate) level = "MODERATE";
    else if (depth_m >= th.low) level = "LOW";

    if (hazard >= th.hazard_upgrade && (level == "LOW" || level == "MODERATE")) {
        level = "HIGH";
    }
    return level;
}

std::vector<Village> load_villages_csv(const std::string& path,
                                       double origin_x, double origin_y,
                                       double dx, int ny, int nx,
                                       const std::string& /*proj_hint*/) {
    std::ifstream ifs(path);
    if (!ifs) throw std::runtime_error("Cannot open villages CSV: " + path);

    std::string header;
    if (!std::getline(ifs, header)) return {};

    std::vector<std::string> cols;
    {
        std::istringstream hs(header);
        std::string c;
        while (std::getline(hs, c, ',')) {
            while (!c.empty() && (c.back() == '\r' || c.back() == ' ')) c.pop_back();
            cols.push_back(c);
        }
    }

    int i_name = 0, i_lon = 1, i_lat = 2, i_pop = 3, i_row = -1, i_col = -1;
    for (int k = 0; k < static_cast<int>(cols.size()); ++k) {
        if (cols[k] == "name") i_name = k;
        else if (cols[k] == "lon") i_lon = k;
        else if (cols[k] == "lat") i_lat = k;
        else if (cols[k] == "population") i_pop = k;
        else if (cols[k] == "row") i_row = k;
        else if (cols[k] == "col") i_col = k;
    }

    std::vector<Village> out;
    std::string line;
    while (std::getline(ifs, line)) {
        if (line.empty()) continue;
        std::vector<std::string> f;
        std::istringstream ls(line);
        std::string item;
        while (std::getline(ls, item, ',')) {
            while (!item.empty() && (item.back() == '\r' || item.back() == ' ')) item.pop_back();
            f.push_back(item);
        }
        if (static_cast<int>(f.size()) <= std::max({i_name, i_lon, i_lat, i_pop})) continue;

        Village v;
        v.name = f[i_name];
        v.lon = std::stod(f[i_lon]);
        v.lat = std::stod(f[i_lat]);
        v.population = std::stol(f[i_pop]);

        if (i_row >= 0 && i_col >= 0 && i_row < static_cast<int>(f.size()) &&
            i_col < static_cast<int>(f.size())) {
            v.row = std::clamp(std::stoi(f[i_row]), 0, ny - 1);
            v.col = std::clamp(std::stoi(f[i_col]), 0, nx - 1);
        } else {
            // Fallback linear mapping if row/col were not pre-populated by preprocess
            const double gx = origin_x + (v.lon - 73.0) * 92500.0;
            const double gy = origin_y + (33.7 - v.lat) * 111000.0;
            v.col = std::clamp(static_cast<int>((gx - origin_x) / dx), 0, nx - 1);
            v.row = std::clamp(static_cast<int>((gy - origin_y) / dx), 0, ny - 1);
        }
        out.push_back(v);
    }
    return out;
}

std::vector<VillageRisk> classify_villages(const std::vector<real_t>& dmax_global,
                                           const std::vector<real_t>& hzmax_global,
                                           const std::vector<real_t>& arrival_global,
                                           int ny, int nx,
                                           const std::vector<Village>& villages,
                                           const RiskThresholds& th) {
    std::vector<VillageRisk> out;
    out.reserve(villages.size());

    for (const auto& v : villages) {
        double max_d = 0.0;
        double max_hz = 0.0;
        double min_arr = -1.0;

        const int r0 = std::max(0, v.row - 1);
        const int r1 = std::min(ny - 1, v.row + 1);
        const int c0 = std::max(0, v.col - 1);
        const int c1 = std::min(nx - 1, v.col + 1);

        for (int r = r0; r <= r1; ++r) {
            for (int c = c0; c <= c1; ++c) {
                const std::size_t idx = static_cast<std::size_t>(r) * nx + c;
                max_d = std::max(max_d, static_cast<double>(dmax_global[idx]));
                max_hz = std::max(max_hz, static_cast<double>(hzmax_global[idx]));
                const double arr = static_cast<double>(arrival_global[idx]);
                if (arr >= 0.0 && (min_arr < 0.0 || arr < min_arr)) {
                    min_arr = arr;
                }
            }
        }

        VillageRisk vr;
        vr.name = v.name;
        vr.lon = v.lon;
        vr.lat = v.lat;
        vr.population = v.population;
        vr.max_depth_m = std::round(max_d * 100.0) / 100.0;
        vr.hazard = std::round(max_hz * 100.0) / 100.0;
        vr.arrival_min = min_arr;
        vr.level = classify_level(max_d, max_hz, th);
        out.push_back(vr);
    }

    std::sort(out.begin(), out.end(), [](const VillageRisk& a, const VillageRisk& b) {
        const int ra = level_rank(a.level);
        const int rb = level_rank(b.level);
        if (ra != rb) return ra > rb;
        const double aa = (a.arrival_min >= 0.0) ? a.arrival_min : 1e9;
        const double ab = (b.arrival_min >= 0.0) ? b.arrival_min : 1e9;
        if (aa != ab) return aa < ab;
        return a.max_depth_m > b.max_depth_m;
    });

    return out;
}

void write_villages_json(const std::string& path, const std::vector<VillageRisk>& results) {
    std::ofstream ofs(path);
    if (!ofs) throw std::runtime_error("Cannot write villages JSON: " + path);
    ofs << "[\n";
    for (std::size_t i = 0; i < results.size(); ++i) {
        const auto& v = results[i];
        ofs << "  {"
            << "\"name\":\"" << json_escape(v.name) << "\","
            << "\"lon\":" << v.lon << ","
            << "\"lat\":" << v.lat << ","
            << "\"population\":" << v.population << ","
            << "\"max_depth_m\":" << v.max_depth_m << ","
            << "\"hazard\":" << v.hazard << ","
            << "\"arrival_min\":";
        if (v.arrival_min >= 0.0) ofs << v.arrival_min;
        else ofs << "null";
        ofs << ","
            << "\"level\":\"" << v.level << "\""
            << "}";
        if (i + 1 < results.size()) ofs << ",";
        ofs << "\n";
    }
    ofs << "]\n";
}

} // namespace fw
