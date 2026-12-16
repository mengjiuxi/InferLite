#include <cuda_runtime.h>

#include <algorithm>
#include <chrono>
#include <cstddef>
#include <cstdio>
#include <cstdlib>
#include <vector>

void check_runtime(cudaError_t status) {
    if (status != cudaSuccess) {
        std::fprintf(stderr, "CUDA error: %s\n", cudaGetErrorString(status));

        std::exit(EXIT_FAILURE);
    }
}

double measure_transfer(void *dst, const void *src, std::size_t bytes,
                        cudaMemcpyKind direction) {
    using Clock = std::chrono::steady_clock;

    const auto start = Clock::now();

    check_runtime(cudaMemcpy(dst, src, bytes, direction));

    check_runtime(cudaDeviceSynchronize());

    const auto end = Clock::now();

    return std::chrono::duration<double>(end - start).count();
}

void benchmark(const char *label, unsigned char *h_input,
               unsigned char *h_output, unsigned char *d_data,
               std::size_t bytes) {
    constexpr int warmup_iterations = 2;
    constexpr int iterations = 10;

    double h2d_total = 0.0;
    double d2h_total = 0.0;

    for (int i = 0; i < warmup_iterations + iterations; ++i) {
        std::fill_n(h_output, bytes, 0);

        const auto h2d =
            measure_transfer(d_data, h_input, bytes, cudaMemcpyHostToDevice);

        const auto d2h =
            measure_transfer(h_output, d_data, bytes, cudaMemcpyDeviceToHost);

        const bool correct = std::equal(h_input, h_input + bytes, h_output);

        if (!correct) {
            std::fprintf(stderr, "Transfer failed\n");
            std::exit(EXIT_FAILURE);
        }

        if (i >= warmup_iterations) {
            h2d_total += h2d;
            d2h_total += d2h;
        }
    }

    const double h2d_mean = h2d_total / iterations;
    const double d2h_mean = d2h_total / iterations;

    const double gigabytes = static_cast<double>(bytes) / 1e9;

    std::printf("\n%s\n", label);

    std::printf("H2D: %.3f ms, %.3f GB/s\n", h2d_mean * 1e3,
                gigabytes / h2d_mean);

    std::printf("D2H: %.3f ms, %.3f GB/s\n", d2h_mean * 1e3,
                gigabytes / d2h_mean);

    std::printf("Correctness: PASS\n");
}

int main() {
    constexpr std::size_t MiB = 1024 * 1024;
    constexpr std::size_t bytes = 64 * MiB;

    check_runtime(cudaSetDevice(0));

    // Ordinary pageable host memory.
    std::vector<unsigned char> pageable_input(bytes);
    std::vector<unsigned char> pageable_output(bytes);

    // Pinned host memory.
    unsigned char *pinned_input = nullptr;
    unsigned char *pinned_output = nullptr;

    check_runtime(cudaMallocHost(&pinned_input, bytes));
    check_runtime(cudaMallocHost(&pinned_output, bytes));

    // Device memory.
    unsigned char *d_data = nullptr;

    check_runtime(cudaMalloc(&d_data, bytes));

    // Initialise identical reference data.
    for (std::size_t i = 0; i < bytes; ++i) {
        const auto value = static_cast<unsigned char>(1 + i % 251);

        pageable_input[i] = value;
        pinned_input[i] = value;
    }

    std::fill_n(pinned_output, bytes, 0);

    // Inspect pinned memory attributes.
    cudaPointerAttributes attributes{};

    check_runtime(cudaPointerGetAttributes(&attributes, pinned_input));

    std::printf("Transfer size: %zu MiB\n", bytes / MiB);

    std::printf("Pinned memory classified as host: %s\n",
                attributes.type == cudaMemoryTypeHost ? "true" : "false");

    std::printf("Pinned host pointer: %p\n", attributes.hostPointer);

    std::printf("Pinned device pointer: %p\n", attributes.devicePointer);

    benchmark("Pageable memory", pageable_input.data(), pageable_output.data(),
              d_data, bytes);

    benchmark("Pinned memory", pinned_input, pinned_output, d_data, bytes);

    check_runtime(cudaFree(d_data));

    check_runtime(cudaFreeHost(pinned_input));
    check_runtime(cudaFreeHost(pinned_output));

    return EXIT_SUCCESS;
}