#include "attention.hpp"

#include <cstdlib>
#include <fstream>
#include <iostream>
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
    if (argc != 7) {
        std::cerr << "Usage: dump_attention S d Q.bin K.bin V.bin O.bin\n";
        return 1;
    }
    int S = std::atoi(argv[1]);
    int d = std::atoi(argv[2]);

    const size_t n = static_cast<size_t>(S) * d;
    std::vector<float> Q(n), K(n), V(n), O(n, 0.0f);

    if (!read_bin(argv[3], Q) || !read_bin(argv[4], K) || !read_bin(argv[5], V)) {
        std::cerr << "Failed to read input binaries\n";
        return 1;
    }

    self_attention_cpu(S, d, Q.data(), K.data(), V.data(), O.data());

    if (!write_bin(argv[6], O)) {
        std::cerr << "Failed to write output binary\n";
        return 1;
    }
    return 0;
}
