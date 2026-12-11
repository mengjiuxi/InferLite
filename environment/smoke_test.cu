#include <cuda_runtime.h>

#include <cstdlib>
#include <iostream>
#include <vector>

#define CUDA_CHECK(call)                                      \
    do {                                                      \
        const cudaError_t error = (call);                     \
        if (error != cudaSuccess) {                           \
            std::cerr << __FILE__ << ":" << __LINE__ << ": "  \
                      << cudaGetErrorString(error) << '\n';   \
            std::exit(EXIT_FAILURE);                          \
        }                                                     \
    } while (false)

__global__ void doubleIndex(int* output, int n)
{
    const int i = blockIdx.x * blockDim.x + threadIdx.x;

    if (i < n)
        output[i] = 2 * i;
}

int main()
{
    constexpr int N = 1 << 20;
    constexpr int threads = 256;
    constexpr int blocks = (N + threads - 1) / threads;

    const auto bytes = N * sizeof(int);

    std::vector<int> hostOutput(N);

    int* deviceOutput = nullptr;
    CUDA_CHECK(cudaMalloc(&deviceOutput, bytes));

    cudaEvent_t start, stop;

    CUDA_CHECK(cudaEventCreate(&start));
    CUDA_CHECK(cudaEventCreate(&stop));

    CUDA_CHECK(cudaEventRecord(start));

    doubleIndex<<<blocks, threads>>>(deviceOutput, N);

    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaEventRecord(stop));
    CUDA_CHECK(cudaEventSynchronize(stop));

    float milliseconds = 0.0f;

    CUDA_CHECK(
        cudaEventElapsedTime(&milliseconds, start, stop)
    );

    CUDA_CHECK(cudaMemcpy(
        hostOutput.data(),
        deviceOutput,
        bytes,
        cudaMemcpyDeviceToHost
    ));

    bool correct = true;

    for (int i = 0; i < N; ++i) {
        if (hostOutput[i] != 2 * i) {
            std::cerr << "Mismatch at index " << i << '\n';
            correct = false;
            break;
        }
    }

    CUDA_CHECK(cudaEventDestroy(start));
    CUDA_CHECK(cudaEventDestroy(stop));
    CUDA_CHECK(cudaFree(deviceOutput));

    std::cout << "Elements: " << N << '\n';
    std::cout << "Blocks: " << blocks << '\n';
    std::cout << "Threads per block: " << threads << '\n';
    std::cout << "Kernel time: " << milliseconds << " ms\n";
    std::cout << "Result: "
              << (correct ? "PASS" : "FAIL") << '\n';

    return correct ? EXIT_SUCCESS : EXIT_FAILURE;
}
