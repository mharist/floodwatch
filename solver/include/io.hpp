#pragma once

#include "grid.hpp"
#include "timers.hpp"
#include <cstdint>
#include <fstream>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace fw {

struct DemMeta {
    int nx = 0;
    int ny = 0;
    double dx = 90.0;
    double origin_x = 0.0;
    double origin_y = 0.0;
    double south = 0.0;
    double west = 0.0;
    double north = 0.0;
    double east = 0.0;
    std::string crs = "EPSG:32643";
    std::string dtype = "float32";
};

inline std::string read_text_file(const std::string& path) {
    std::ifstream ifs(path);
    if (!ifs) throw std::runtime_error("Cannot open file: " + path);
    std::ostringstream ss;
    ss << ifs.rdbuf();
    return ss.str();
}

inline double extract_json_number(const std::string& json, const std::string& key, double def_val) {
    const std::string pat = "\"" + key + "\"";
    auto pos = json.find(pat);
    if (pos == std::string::npos) return def_val;
    pos = json.find(':', pos + pat.size());
    if (pos == std::string::npos) return def_val;
    pos++;
    while (pos < json.size() && (json[pos] == ' ' || json[pos] == '\t')) pos++;
    try {
        return std::stod(json.substr(pos));
    } catch (...) {
        return def_val;
    }
}

inline std::string extract_json_string(const std::string& json, const std::string& key, const std::string& def_val) {
    const std::string pat = "\"" + key + "\"";
    auto pos = json.find(pat);
    if (pos == std::string::npos) return def_val;
    pos = json.find(':', pos + pat.size());
    if (pos == std::string::npos) return def_val;
    pos = json.find('"', pos + 1);
    if (pos == std::string::npos) return def_val;
    auto end = json.find('"', pos + 1);
    if (end == std::string::npos) return def_val;
    return json.substr(pos + 1, end - pos - 1);
}

inline DemMeta load_dem_meta(const std::string& path) {
    const std::string txt = read_text_file(path);
    DemMeta m;
    m.nx = static_cast<int>(extract_json_number(txt, "nx", 0));
    m.ny = static_cast<int>(extract_json_number(txt, "ny", 0));
    m.dx = extract_json_number(txt, "dx", 90.0);
    m.origin_x = extract_json_number(txt, "origin_x", 0.0);
    m.origin_y = extract_json_number(txt, "origin_y", 0.0);
    m.south = extract_json_number(txt, "south", 33.0);
    m.west = extract_json_number(txt, "west", 72.5);
    m.north = extract_json_number(txt, "north", 34.0);
    m.east = extract_json_number(txt, "east", 73.5);
    m.crs = extract_json_string(txt, "crs", "EPSG:32643");
    m.dtype = extract_json_string(txt, "dtype", "float32");
    if (m.nx <= 0 || m.ny <= 0) {
        throw std::runtime_error("Invalid DEM metadata nx/ny in " + path);
    }
    return m;
}

inline std::vector<real_t> load_dem_bin(const std::string& path, const DemMeta& meta) {
    std::ifstream ifs(path, std::ios::binary);
    if (!ifs) throw std::runtime_error("Cannot open DEM binary: " + path);
    const std::size_t n = static_cast<std::size_t>(meta.nx) * static_cast<std::size_t>(meta.ny);
    std::vector<real_t> out(n);
    if (meta.dtype == "float64") {
        std::vector<double> buf(n);
        ifs.read(reinterpret_cast<char*>(buf.data()), static_cast<std::streamsize>(n * sizeof(double)));
        if (!ifs) throw std::runtime_error("Short read on float64 DEM: " + path);
        for (std::size_t i = 0; i < n; ++i) out[i] = static_cast<real_t>(buf[i]);
    } else {
        std::vector<float> buf(n);
        ifs.read(reinterpret_cast<char*>(buf.data()), static_cast<std::streamsize>(n * sizeof(float)));
        if (!ifs) throw std::runtime_error("Short read on float32 DEM: " + path);
        for (std::size_t i = 0; i < n; ++i) out[i] = static_cast<real_t>(buf[i]);
    }
    return out;
}

inline void write_float32_bin(const std::string& path, const std::vector<real_t>& arr) {
    std::ofstream ofs(path, std::ios::binary);
    if (!ofs) throw std::runtime_error("Cannot write binary snapshot: " + path);
    std::vector<float> buf(arr.size());
    for (std::size_t i = 0; i < arr.size(); ++i) buf[i] = static_cast<float>(arr[i]);
    ofs.write(reinterpret_cast<const char*>(buf.data()), static_cast<std::streamsize>(buf.size() * sizeof(float)));
}

inline std::vector<InflowPoint> load_inflow_csv(const std::string& path) {
    std::vector<InflowPoint> pts;
    if (path.empty()) return pts;
    std::ifstream ifs(path);
    if (!ifs) return pts;
    std::string line;
    bool first = true;
    while (std::getline(ifs, line)) {
        if (line.empty()) continue;
        if (first) {
            first = false;
            if (line.find("time") != std::string::npos) continue;
        }
        std::istringstream ss(line);
        std::string a, b;
        if (std::getline(ss, a, ',') && std::getline(ss, b, ',')) {
            InflowPoint p;
            p.time_s = std::stod(a) * 60.0;
            p.discharge_m3s = std::stod(b);
            pts.push_back(p);
        }
    }
    return pts;
}

inline double eval_inflow(const std::vector<InflowPoint>& pts, double t_s) {
    if (pts.empty()) return 0.0;
    if (t_s <= pts.front().time_s) return pts.front().discharge_m3s;
    if (t_s >= pts.back().time_s) return pts.back().discharge_m3s;
    for (std::size_t k = 1; k < pts.size(); ++k) {
        if (t_s <= pts[k].time_s) {
            const double span = pts[k].time_s - pts[k - 1].time_s;
            const double w = (span > 0.0) ? ((t_s - pts[k - 1].time_s) / span) : 0.0;
            return pts[k - 1].discharge_m3s * (1.0 - w) + pts[k].discharge_m3s * w;
        }
    }
    return pts.back().discharge_m3s;
}

inline void save_checkpoint(const std::string& path, double t_s, int snap_k, int step_count,
                            const GridState& g) {
    std::ofstream ofs(path, std::ios::binary);
    if (!ofs) throw std::runtime_error("Cannot write checkpoint: " + path);
    const std::uint64_t magic = 0x4657434B50543031ULL; // "FWCKPT01"
    const std::uint64_t n = static_cast<std::uint64_t>(g.total_cells());
    ofs.write(reinterpret_cast<const char*>(&magic), sizeof(magic));
    ofs.write(reinterpret_cast<const char*>(&t_s), sizeof(t_s));
    ofs.write(reinterpret_cast<const char*>(&snap_k), sizeof(snap_k));
    ofs.write(reinterpret_cast<const char*>(&step_count), sizeof(step_count));
    ofs.write(reinterpret_cast<const char*>(&n), sizeof(n));
    auto wr = [&](const std::vector<real_t>& v) {
        ofs.write(reinterpret_cast<const char*>(v.data()), static_cast<std::streamsize>(n * sizeof(real_t)));
    };
    wr(g.h); wr(g.hu); wr(g.hv); wr(g.dmax); wr(g.hzmax); wr(g.arrival_min);
}

inline bool load_checkpoint(const std::string& path, double& t_s, int& snap_k, int& step_count,
                            GridState& g) {
    std::ifstream ifs(path, std::ios::binary);
    if (!ifs) return false;
    std::uint64_t magic = 0, n = 0;
    ifs.read(reinterpret_cast<char*>(&magic), sizeof(magic));
    if (magic != 0x4657434B50543031ULL) return false;
    ifs.read(reinterpret_cast<char*>(&t_s), sizeof(t_s));
    ifs.read(reinterpret_cast<char*>(&snap_k), sizeof(snap_k));
    ifs.read(reinterpret_cast<char*>(&step_count), sizeof(step_count));
    ifs.read(reinterpret_cast<char*>(&n), sizeof(n));
    if (n != static_cast<std::uint64_t>(g.total_cells())) return false;
    auto rd = [&](std::vector<real_t>& v) {
        ifs.read(reinterpret_cast<char*>(v.data()), static_cast<std::streamsize>(n * sizeof(real_t)));
    };
    rd(g.h); rd(g.hu); rd(g.hv); rd(g.dmax); rd(g.hzmax); rd(g.arrival_min);
    return static_cast<bool>(ifs);
}

inline std::uint64_t fnv1a_hash(const std::vector<real_t>& data) {
    std::uint64_t h = 14695981039346656037ULL;
    const unsigned char* p = reinterpret_cast<const unsigned char*>(data.data());
    const std::size_t bytes = data.size() * sizeof(real_t);
    for (std::size_t i = 0; i < bytes; ++i) {
        h ^= p[i];
        h *= 1099511628211ULL;
    }
    return h;
}

} // namespace fw
