#include <cuda_runtime.h>

#include <chrono>
#include <cstddef>
#include <cstdio>
#include <cstdlib>

void check_runtime(cudaError_t status) {
    if (status != cudaSuccess) {
        std::fprintf(stderr, "CUDA error: %s\n", cudaGetErrorString(status));

        std::exit(EXIT_FAILURE);
    }
}

std::size_t get_free_memory() {
    std::size_t free_bytes{};
    std::size_t total_bytes{};

    check_runtime(cudaMemGetInfo(&free_bytes, &total_bytes));

    return free_bytes;
}

int main() {
    using Clock = std::chrono::steady_clock;

    constexpr std::size_t MiB = 1024 * 1024;
    constexpr std::size_t bytes = 256 * MiB;

    check_runtime(cudaSetDevice(0));

    const auto before = get_free_memory();

    float *d_data = nullptr;

    const auto alloc_start = Clock::now();

    check_runtime(cudaMalloc(&d_data, bytes));

    const auto alloc_end = Clock::now();

    const auto after_alloc = get_free_memory();

    std::printf("Device address: %p\n", static_cast<void *>(d_data));

    const auto free_start = Clock::now();

    check_runtime(cudaFree(d_data));

    const auto free_end = Clock::now();

    d_data = nullptr;

    const auto after_free = get_free_memory();

    const auto alloc_us =
        std::chrono::duration<double, std::micro>(alloc_end - alloc_start)
            .count();

    const auto free_us =
        std::chrono::duration<double, std::micro>(free_end - free_start)
            .count();

    std::printf("Requested:     %zu MiB\n", bytes / MiB);
    std::printf("Before alloc:  %.3f MiB\n", static_cast<double>(before) / MiB);
    std::printf("After alloc:   %.3f MiB\n",
                static_cast<double>(after_alloc) / MiB);
    std::printf("After free:    %.3f MiB\n",
                static_cast<double>(after_free) / MiB);

    std::printf("cudaMalloc:    %.3f us\n", alloc_us);
    std::printf("cudaFree:      %.3f us\n", free_us);

    return EXIT_SUCCESS;
}