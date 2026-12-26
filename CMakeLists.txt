cmake_minimum_required(VERSION 3.16)
project(gemm_project LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

find_package(OpenMP REQUIRED)

add_library(gemm STATIC
    src/gemm_naive.cpp
    src/gemm_blocked.cpp
    src/gemm_avx2.cpp
    src/gemm_omp.cpp
    src/attention.cpp
)
target_include_directories(gemm PUBLIC include)
target_compile_options(gemm PRIVATE -O3 -Wall -Wextra -Wpedantic)
target_link_libraries(gemm PUBLIC OpenMP::OpenMP_CXX)

# Enable AVX2 + FMA only on the AVX2/OpenMP micro-kernel TUs so baseline kernels stay unchanged.
set_source_files_properties(src/gemm_avx2.cpp src/gemm_omp.cpp PROPERTIES COMPILE_OPTIONS "-mavx2;-mfma")

add_executable(bench_gemm src/bench_gemm.cpp)
target_link_libraries(bench_gemm PRIVATE gemm)
target_compile_options(bench_gemm PRIVATE -O3 -Wall -Wextra -Wpedantic)

add_executable(dump_gemm src/dump_gemm.cpp)
target_link_libraries(dump_gemm PRIVATE gemm)
target_compile_options(dump_gemm PRIVATE -O3 -Wall -Wextra -Wpedantic)

add_executable(bench_attention src/bench_attention.cpp)
target_link_libraries(bench_attention PRIVATE gemm)
target_compile_options(bench_attention PRIVATE -O3 -Wall -Wextra -Wpedantic)

add_executable(dump_attention src/dump_attention.cpp)
target_link_libraries(dump_attention PRIVATE gemm)
target_compile_options(dump_attention PRIVATE -O3 -Wall -Wextra -Wpedantic)
