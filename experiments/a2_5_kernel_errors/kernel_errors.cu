#include <cuda_runtime.h>

#include <cassert>
#include <cstdio>
#include <cstdlib>
#include <string_view>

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

void print_status(
    const char* label,
    cudaError_t status
)
{
    std::printf(
        "%s: %s (%d)\n",
        label,
        cudaGetErrorName(status),
        static_cast<int>(status)
    );
}

__global__ void test_kernel(int value)
{
    assert(value > 0);
}

int main(int argc, char** argv)
{
    if (argc != 2)
    {
        std::fprintf(
            stderr,
            "Usage: %s valid|invalid|assert\n",
            argv[0]
        );

        return EXIT_FAILURE;
    }

    const std::string_view mode = argv[1];

    if (mode != "valid" &&
        mode != "invalid" &&
        mode != "assert")
    {
        return EXIT_FAILURE;
    }

    check_runtime(cudaSetDevice(0));

    // Inspect device capabilities.
    cudaDeviceProp properties{};

    check_runtime(
        cudaGetDeviceProperties(&properties, 0)
    );

    std::printf(
        "Device: %s\n",
        properties.name
    );

    std::printf(
        "Device max threads per block: %d\n",
        properties.maxThreadsPerBlock
    );

    // Inspect kernel-specific resource requirements.
    cudaFuncAttributes attributes{};

    check_runtime(
        cudaFuncGetAttributes(
            &attributes,
            test_kernel
        )
    );

    std::printf(
        "Kernel max threads per block: %d\n",
        attributes.maxThreadsPerBlock
    );

    std::printf(
        "Registers per thread: %d\n",
        attributes.numRegs
    );

    // Verify a clean initial error state.
    check_runtime(cudaGetLastError());

    // Select the experimental configuration.
    const unsigned int blocks =
        mode == "invalid" ? 0u : 1u;

    const int value =
        mode == "assert" ? 0 : 1;

    // Submit the kernel.
    test_kernel<<<blocks, 1>>>(value);

    if (mode == "invalid")
    {
        // Observe the error without clearing it.
        const auto peek1 = cudaPeekAtLastError();
        const auto peek2 = cudaPeekAtLastError();

        // Retrieve and clear the error.
        const auto get = cudaGetLastError();

        // Inspect the error state again.
        const auto after = cudaPeekAtLastError();

        print_status("First peek", peek1);
        print_status("Second peek", peek2);
        print_status("Get last error", get);
        print_status("After clearing", after);

        const bool expected_error =
            peek1 == cudaErrorInvalidValue ||
            peek1 == cudaErrorInvalidConfiguration;

        const bool correct =
            expected_error &&
            peek2 == peek1 &&
            get == peek1 &&
            after == cudaSuccess;

        std::printf(
            "Experiment: %s\n",
            correct ? "PASS" : "FAIL"
        );

        return correct
            ? EXIT_SUCCESS
            : EXIT_FAILURE;
    }

    const auto launch_status = cudaGetLastError();

    print_status("Launch status", launch_status);

    // An asynchronous failure may already be visible.
    if (launch_status != cudaSuccess)
    {
        const bool expected =
            mode == "assert" &&
            launch_status == cudaErrorAssert;

        std::printf(
            "Experiment: %s\n",
            expected ? "PASS" : "FAIL"
        );

        return expected
            ? EXIT_SUCCESS
            : EXIT_FAILURE;
    }

    const auto sync_status = cudaDeviceSynchronize();

    print_status("Synchronisation status", sync_status);

    const bool correct =
        mode == "valid"
            ? sync_status == cudaSuccess
            : sync_status == cudaErrorAssert;

    std::printf(
        "Experiment: %s\n",
        correct ? "PASS" : "FAIL"
    );

    return correct
        ? EXIT_SUCCESS
        : EXIT_FAILURE;
}