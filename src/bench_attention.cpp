#include "attention.hpp"

#include <algorithm>
#include <cstdlib>
#include <iomanip>
#include <iostream>
#include <random>
#include <vector>

static double median(std::vector<double>& v) {
    std::sort(v.begin(), v.end());
    size_t n = v.size();
    if (n % 2 == 1) return v[n / 2];
    return 0.5 * (v[n / 2 - 1] + v[n / 2]);
}

int main(int argc, char** argv) {
    int S = (argc > 1) ? std::atoi(argv[1]) : 512;
    int d = (argc > 2) ? std::atoi(argv[2]) : 64;
    int warmup = (argc > 3) ? std::atoi(argv[3]) : 2;
    int trials = (argc > 4) ? std::atoi(argv[4]) : 7;

    const size_t n = static_cast<size_t>(S) * d;
    std::vector<float> Q(n), K(n), V(n), O(n, 0.0f);

    std::mt19937 rng(42);
    std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
    for (auto& x : Q) x = dist(rng);
    for (auto& x : K) x = dist(rng);
    for (auto& x : V) x = dist(rng);

    AttentionTimingsMs t;
    for (int w = 0; w < warmup; ++w) {
        self_attention_cpu_timed(S, d, Q.data(), K.data(), V.data(), O.data(), t);
    }

    std::vector<double> t_tr, t_qk, t_sm, t_pv, t_tot;
    for (int i = 0; i < trials; ++i) {
        self_attention_cpu_timed(S, d, Q.data(), K.data(), V.data(), O.data(), t);
        t_tr.push_back(t.transpose_ms);
        t_qk.push_back(t.qk_gemm_ms);
        t_sm.push_back(t.softmax_ms);
        t_pv.push_back(t.pv_gemm_ms);
        t_tot.push_back(t.total_ms);
    }

    double med_tr = median(t_tr);
    double med_qk = median(t_qk);
    double med_sm = median(t_sm);
    double med_pv = median(t_pv);
    double med_tot = median(t_tot);

    double checksum = 0.0;
    for (float x : O) checksum += x;

    std::cout << std::fixed << std::setprecision(3)
              << "attention S=" << S << " d=" << d
              << "  total=" << med_tot << " ms"
              << "  [transpose=" << med_tr
              << "  QKt=" << med_qk
              << "  softmax=" << med_sm
              << "  PV=" << med_pv << " ms]"
              << "  checksum=" << checksum << "\n";
    return 0;
}
