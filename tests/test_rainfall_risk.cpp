#include "backend.hpp"
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <fstream>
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

// 6. IDW reproduces station values exactly at station locations + linear time interp
void test_rainfall_idw() {
    const std::string tmp_csv = "test_rain_tmp.csv";
    {
        std::ofstream ofs(tmp_csv);
        ofs << "station,x,y,time_min,mm_per_h\n";
        ofs << "S1,50.0,50.0,0,18.0\n";
        ofs << "S1,50.0,50.0,60,36.0\n";
        ofs << "S2,250.0,250.0,0,72.0\n";
        ofs << "S2,250.0,250.0,60,0.0\n";
    }

    RainfallField rf;
    rf.load_csv(tmp_csv, 0.0, 0.0, 100.0, 0, 3, 0, 3, 2.0, false);

    GridState g;
    g.allocate(3, 3);
    // At t = 30 min (1800 s): S1 = 27.0 mm/h, S2 = 36.0 mm/h
    rf.evaluate(1800.0, g, false);

    // Cell (j=1, i=1) has center (50.0, 50.0) -> exact S1 location
    const double s1_expected = 27.0 / 3.6e6;
    const double s1_actual = static_cast<double>(g.rain[g.idx(1, 1)]);
    CHECK(std::abs(s1_actual - s1_expected) < 1e-12);

    // Cell (j=3, i=3) has center (250.0, 250.0) -> exact S2 location
    const double s2_expected = 36.0 / 3.6e6;
    const double s2_actual = static_cast<double>(g.rain[g.idx(3, 3)]);
    CHECK(std::abs(s2_actual - s2_expected) < 1e-12);

    std::remove(tmp_csv.c_str());
    std::printf("[PASS] rainfall_idw: exact station reproduction & temporal interpolation\n");
}

// 7. Risk classification thresholds: 0.1 / 0.5 / 1.0 / 2.0 m boundaries
void test_risk_thresholds() {
    RiskThresholds th;
    CHECK(classify_level(0.05, 0.0, th) == "NONE");
    CHECK(classify_level(0.10, 0.0, th) == "LOW");
    CHECK(classify_level(0.49, 0.0, th) == "LOW");
    CHECK(classify_level(0.50, 0.0, th) == "MODERATE");
    CHECK(classify_level(0.99, 0.0, th) == "MODERATE");
    CHECK(classify_level(1.00, 0.0, th) == "HIGH");
    CHECK(classify_level(1.99, 0.0, th) == "HIGH");
    CHECK(classify_level(2.00, 0.0, th) == "SEVERE");

    // Fast shallow flow hazard upgrade: h*|v| >= 1.0 upgrades LOW/MODERATE to HIGH
    CHECK(classify_level(0.30, 1.05, th) == "HIGH");
    CHECK(classify_level(0.60, 1.20, th) == "HIGH");
    CHECK(classify_level(2.20, 1.50, th) == "SEVERE");

    std::printf("[PASS] risk_thresholds: all boundary and hazard-upgrade checks passed\n");
}

int main() {
    test_rainfall_idw();
    test_risk_thresholds();
    return 0;
}
