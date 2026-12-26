#include "gemm.hpp"

#include <cstdlib>
#include <fstream>
#include <iostream>
#include <string>
#include <vector>

static bool read_bin(const char* path, std::vector<float>& buf) {
    std::ifstream in(path, std::ios::binary);
    if (!in) return false;
    return static_cast<bool>(
        in.read(reinterpret_cast<char*>(buf.data()),
                static_cast<std::streamsize>(buf.size() * sizeof(float))));
}

static bool write_bin(const char* path, const std::vector<float>& buf) {
    std::ofstream out(path, std::ios::binary);
    if (!out) return false;
    return static_cast<bool>(
        out.write(reinterpret_cast<const char*>(buf.data()),
                  static_cast<std::streamsize>(buf.size() * sizeof(float))));
}

int main(int argc, char** argv) {
    if (argc != 8) {
        std::cerr << "Usage: dump_gemm <naive|ikj|blocked|avx2|omp> M N K A.bin B.bin C.bin\n";
        return 1;
    }
    std::string mode = argv[1];
    int M = std::atoi(argv[2]);
    int N = std::atoi(argv[3]);
    int K = std::atoi(argv[4]);

    std::vector<float> A(static_cast<size_t>(M) * K);
    std::vector<float> B(static_cast<size_t>(K) * N);
    std::vector<float> C(static_cast<size_t>(M) * N, 0.0f);

    if (!read_bin(argv[5], A) || !read_bin(argv[6], B)) {
        std::cerr << "Failed to read input binaries\n";
        return 1;
    }

    if (mode == "naive") {
        gemm_naive(M, N, K, A.data(), K, B.data(), N, C.data(), N);
    } else if (mode == "ikj") {
        gemm_ikj(M, N, K, A.data(), K, B.data(), N, C.data(), N);
    } else if (mode == "blocked") {
        gemm_blocked(M, N, K, A.data(), K, B.data(), N, C.data(), N);
    } else if (mode == "avx2") {
        gemm_avx2(M, N, K, A.data(), K, B.data(), N, C.data(), N);
    } else if (mode == "omp") {
        gemm_omp(M, N, K, A.data(), K, B.data(), N, C.data(), N);
    } else {
        std::cerr << "Unknown kernel: " << mode << "\n";
        return 1;
    }

    if (!write_bin(argv[7], C)) {
        std::cerr << "Failed to write output binary\n";
        return 1;
    }
    return 0;
}
