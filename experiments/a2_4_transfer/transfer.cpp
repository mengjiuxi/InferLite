#include <cuda_runtime.h>

#include <algorithm>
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

int main() {
    constexpr std::size_t n = 1'048'576;
    constexpr std::size_t bytes = n * sizeof(float);

    check_runtime(cudaSetDevice(0));

    // Allocate host memory.
    std::vector<float> h_input(n);
    std::vector<float> h_output(n, -1.0f);

    // Generate reference data.
    for (std::size_t i = 0; i < n; ++i) {
        h_input[i] = static_cast<float>(i);
    }

    // Allocate device memory.
    float *d_data = nullptr;

    check_runtime(cudaMalloc(&d_data, bytes));

    // Inspect the device pointer.
    cudaPointerAttributes attributes{};

    check_runtime(cudaPointerGetAttributes(&attributes, d_data));

    std::printf("Is device memory: %s\n",
                attributes.type == cudaMemoryTypeDevice ? "true" : "false");

    std::printf("Device ID:      %d\n", attributes.device);
    std::printf("Device pointer: %p\n", attributes.devicePointer);
    std::printf("Host pointer:   %p\n", attributes.hostPointer);

    // Host-to-device transfer.
    check_runtime(
        cudaMemcpy(d_data, h_input.data(), bytes, cudaMemcpyHostToDevice));

    // Device-to-host transfer.
    check_runtime(
        cudaMemcpy(h_output.data(), d_data, bytes, cudaMemcpyDeviceToHost));

    // Independently verify the transferred data.
    const bool correct =
        std::equal(h_input.begin(), h_input.end(), h_output.begin());

    std::printf("Elements: %zu\n", n);
    std::printf("Bytes:    %zu\n", bytes);
    std::printf("Result:   %s\n", correct ? "PASS" : "FAIL");

    check_runtime(cudaFree(d_data));

    return correct ? EXIT_SUCCESS : EXIT_FAILURE;
}