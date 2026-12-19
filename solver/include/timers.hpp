#pragma once

#include <chrono>
#include <cstdio>
#include <sstream>
#include <string>

namespace fw {

struct PhaseTimers {
    double preprocess = 0.0;
    double compute = 0.0;
    double halo = 0.0;
    double reduce = 0.0;
    double io = 0.0;
    double total = 0.0;

    std::string to_json() const {
        std::ostringstream os;
        os << "{"
           << "\"preprocess\":" << preprocess << ","
           << "\"compute\":" << compute << ","
           << "\"halo\":" << halo << ","
           << "\"reduce\":" << reduce << ","
           << "\"io\":" << io << ","
           << "\"total\":" << total
           << "}";
        return os.str();
    }

    void print_table(const std::string& backend_name, int ranks, int threads) const {
        const double denom = total > 0.0 ? total : 1.0;
        std::printf("\n=== FloodWatch Phase Timers (%s, ranks=%d, threads=%d) ===\n",
                    backend_name.c_str(), ranks, threads);
        std::printf("  %-12s %10.4f s  (%5.1f%%)\n", "Preprocess", preprocess, 100.0 * preprocess / denom);
        std::printf("  %-12s %10.4f s  (%5.1f%%)\n", "Compute", compute, 100.0 * compute / denom);
        std::printf("  %-12s %10.4f s  (%5.1f%%)\n", "Halo", halo, 100.0 * halo / denom);
        std::printf("  %-12s %10.4f s  (%5.1f%%)\n", "Reduce", reduce, 100.0 * reduce / denom);
        std::printf("  %-12s %10.4f s  (%5.1f%%)\n", "I/O", io, 100.0 * io / denom);
        std::printf("  %-12s %10.4f s  (100.0%%)\n", "Total", total);
        std::printf("==============================================================\n");
    }
};

class ScopedTimer {
public:
    explicit ScopedTimer(double& target_sec)
        : target_(target_sec), start_(std::chrono::steady_clock::now()) {}

    ~ScopedTimer() {
        const auto end = std::chrono::steady_clock::now();
        target_ += std::chrono::duration<double>(end - start_).count();
    }

    ScopedTimer(const ScopedTimer&) = delete;
    ScopedTimer& operator=(const ScopedTimer&) = delete;

private:
    double& target_;
    std::chrono::steady_clock::time_point start_;
};

} // namespace fw
