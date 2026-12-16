#include <cuda.h>
#include <cuda_runtime.h>

#include <chrono>
#include <cstdio>
#include <cstdlib>

void check_driver(CUresult result) {
  if (result != CUDA_SUCCESS) {
    const char *message = nullptr;
    cuGetErrorString(result, &message);
    std::fprintf(stderr, "CUDA Driver API error: %s\n",
                 message ? message : "Unknown error");
    std::exit(EXIT_FAILURE);
  }
}

void check_runtime(cudaError_t result) {
    if (result != cudaSuccess) {
        std::fprintf(stderr, "CUDA Runtime API error: %s\n",
                    cudaGetErrorString(result));
        std::exit(EXIT_FAILURE);
  }
}

void print_context_state(CUdevice device, const char *label) {
    unsigned int flags{0};
    int active{0};
    check_driver(cuDevicePrimaryCtxGetState(device, &flags, &active));
    std::printf("%s: flags=0x%x, active=%d\n", label, flags, active);
}

int main() {
  using Clock = std::chrono::steady_clock;

  check_driver(cuInit(0));
  CUdevice device{};
  check_driver(cuDeviceGet(&device, 0));
  print_context_state(device, "Before context creation");

  const auto start = Clock::now();
  check_runtime(cudaSetDevice(0));
  const auto end = Clock::now();
  const auto first_us =
      std::chrono::duration<double, std::micro>(end - start).count();
  print_context_state(device, "After context creation");

  const auto start2 = Clock::now();
  check_runtime(cudaSetDevice(0));
  const auto end2 = Clock::now();
  const auto second_us =
      std::chrono::duration<double, std::micro>(end2 - start2).count();
  print_context_state(device, "After second cudaSetDevice");

  CUcontext context{nullptr};

  check_driver(cuCtxGetCurrent(&context));

  std::printf("Current context exists: %s\n", context ? "true" : "false");

  std::printf("First cudaSetDevice took %.3f us\n", first_us);
  std::printf("Second cudaSetDevice took %.3f us\n", second_us);

  return EXIT_SUCCESS;
}