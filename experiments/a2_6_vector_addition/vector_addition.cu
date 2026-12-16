#include <cuda_runtime.h>

#include <vector>
#include <cstdio>
#include <cstdlib>
#include <cstddef>
#include <iterator>
#include <random>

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

__global__ void vector_addition(
    const float* a,
    const float* b,
    float* c,
    std::size_t n
)
{
    const std::size_t i = blockIdx.x * blockDim.x + threadIdx.x;


    if (i < n)
    {
        c[i] = a[i] + b[i];
    }
}

void initialize_vectors(float* a, float* b, std::size_t n, std::mt19937& rng)
{
    std::uniform_real_distribution<float> values(-100.0f, 100.0f);
    for (std::size_t i = 0; i < n; ++i)
    {
        a[i] = values(rng);
        b[i] = values(rng);
    }
}

int main() {
    const std::size_t test_sizes[] = {0, 1, 255, 256, 257, 1003, 1048576, 1048579};
    const std::size_t num_test_sizes = std::size(test_sizes);

    int device_count = 0;
    check_runtime(cudaGetDeviceCount(&device_count));
    if (device_count == 0)
    {
        std::fprintf(stderr, "No CUDA devices are visible.\n");
        return EXIT_FAILURE;
    }

    const int device = 0;  // First GPU visible to this process.
    check_runtime(cudaSetDevice(device));
    cudaDeviceProp properties{};
    check_runtime(cudaGetDeviceProperties(&properties, device));
    std::printf("Using CUDA device %d (%s) of %d visible device(s)\n",
                device, properties.name, device_count);

    // if one or more test fails we return EXIT_FAILURE
    bool all_tests_pass = true;
    std::mt19937 rng(42);  // Fixed seed makes test failures reproducible.
    for (std::size_t i = 0; i < num_test_sizes; ++i)
    {
        const std::size_t n = test_sizes[i];
        if (n == 0)
        {
            continue;
        }

        std::vector<float> host_a(n);
        std::vector<float> host_b(n);
        std::vector<float> host_c(n);
        float* d_a{nullptr};
        float* d_b{nullptr};
        float* d_c{nullptr};

        check_runtime(cudaMalloc(&d_a, n * sizeof(float)));
        check_runtime(cudaMalloc(&d_b, n * sizeof(float)));
        check_runtime(cudaMalloc(&d_c, n * sizeof(float)));

        initialize_vectors(host_a.data(), host_b.data(), n, rng);
        check_runtime(cudaMemcpy(d_a, host_a.data(), n * sizeof(float), cudaMemcpyHostToDevice));
        check_runtime(cudaMemcpy(d_b, host_b.data(), n * sizeof(float), cudaMemcpyHostToDevice));

        const dim3 block_size(256);
        const dim3 grid_size((n + block_size.x - 1) / block_size.x);

        vector_addition<<<grid_size, block_size>>>(d_a, d_b, d_c, n);

        check_runtime(cudaGetLastError());
        check_runtime(cudaDeviceSynchronize());

        // host verify GPU output
        check_runtime(cudaMemcpy(host_c.data(), d_c, n * sizeof(float), cudaMemcpyDeviceToHost));
        // Verify the results on the host
        bool pass = true;
        for (std::size_t j = 0; j < n; ++j)
        {
            if (host_c[j] != host_a[j] + host_b[j])
            {
                pass = false;
                break;
            }
        }

        if (pass)
        {
            std::printf("N = %zu          PASS\n", n);
        }
        else
        {
            std::printf("N = %zu          FAIL\n", n);
            all_tests_pass = false;
        }

        check_runtime(cudaFree(d_a));
        check_runtime(cudaFree(d_b));
        check_runtime(cudaFree(d_c));
    }

    return all_tests_pass ? EXIT_SUCCESS : EXIT_FAILURE;
}
