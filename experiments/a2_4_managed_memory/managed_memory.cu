#include <cuda_runtime.h>

#include <cstddef>
#include <cstdio>
#include <cstdlib>

void check_runtime(cudaError_t status)
{
    if (status != cudaSuccess)
    {
        std::fprintf(
            stderr,
            "CUDA error: %s\n",
            cudaGetErrorString(status)
        );

        std::exit(EXIT_FAILURE);
    }
}

__global__ void increment(float* data, std::size_t n)
{
    const std::size_t i =
        blockIdx.x * blockDim.x + threadIdx.x;

    if (i < n)
    {
        data[i] += 1.0f;
    }
}

bool verify_memory(
    const char* label,
    float* data,
    std::size_t n
)
{
    // Initialise directly from the CPU.
    for (std::size_t i = 0; i < n; ++i)
    {
        data[i] = static_cast<float>(i);
    }

    // Inspect memory attributes.
    cudaPointerAttributes attributes{};

    check_runtime(
        cudaPointerGetAttributes(&attributes, data)
    );

    std::printf("\n%s\n", label);

    std::printf(
        "Memory type:    %d\n",
        static_cast<int>(attributes.type)
    );

    std::printf(
        "Host pointer:   %p\n",
        attributes.hostPointer
    );

    std::printf(
        "Device pointer: %p\n",
        attributes.devicePointer
    );

    // Modify the allocation directly from the GPU.
    constexpr unsigned int threads = 256;

    const auto blocks = static_cast<unsigned int>(
        (n + threads - 1) / threads
    );

    increment<<<blocks, threads>>>(data, n);

    check_runtime(cudaGetLastError());
    check_runtime(cudaDeviceSynchronize());

    // Read the same allocation from the CPU.
    bool correct = true;

    for (std::size_t i = 0; i < n; ++i)
    {
        if (data[i] != static_cast<float>(i) + 1.0f)
        {
            correct = false;
            break;
        }
    }

    std::printf(
        "Correctness:    %s\n",
        correct ? "PASS" : "FAIL"
    );

    return correct;
}

int main()
{
    constexpr std::size_t n = 1'048'576;
    constexpr std::size_t bytes = n * sizeof(float);

    check_runtime(cudaSetDevice(0));

    float* pinned = nullptr;
    float* managed = nullptr;

    check_runtime(cudaMallocHost(&pinned, bytes));
    check_runtime(cudaMallocManaged(&managed, bytes));

    const bool pinned_correct =
        verify_memory("Mapped pinned memory", pinned, n);

    const bool managed_correct =
        verify_memory("Managed memory", managed, n);

    check_runtime(cudaFreeHost(pinned));
    check_runtime(cudaFree(managed));

    return pinned_correct && managed_correct
        ? EXIT_SUCCESS
        : EXIT_FAILURE;
}