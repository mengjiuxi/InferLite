// Build in this directory with nvcc -std=c++17 -O3 -lineinfo -arch=sm_86 broadcast_add.cu -o broadcast_add
// Check with compute-sanitizer --tool memcheck --leak-check full ./broadcast_add --test
// Measure with ./broadcast_add --benchmark

#include <cuda_runtime.h>

#include <algorithm>
#include <array>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

struct Shape
{
    int rows;
    int cols;

    std::size_t element_count() const { return static_cast<std::size_t>(rows) * cols; }
};

const dim3 block(16, 8);

enum class Kernel { conventional, grid_stride };

struct Case
{
    const char* name;
    Kernel kernel;
    dim3 grid;
};

void check_runtime(cudaError_t status)
{
    if (status != cudaSuccess)
        throw std::runtime_error(cudaGetErrorString(status));
}

struct DeviceBuffer
{
    float* data = nullptr;

    explicit DeviceBuffer(std::size_t count)
    {
        if (count)
            check_runtime(cudaMalloc(&data, count * sizeof(float)));
    }

    ~DeviceBuffer() { if (data) cudaFree(data); }
    DeviceBuffer(const DeviceBuffer&) = delete;
    DeviceBuffer& operator=(const DeviceBuffer&) = delete;
};

struct Event
{
    cudaEvent_t handle;
    Event() { check_runtime(cudaEventCreate(&handle)); }
    ~Event() { cudaEventDestroy(handle); }
    Event(const Event&) = delete;
    Event& operator=(const Event&) = delete;
};

struct Workload
{
    Shape shape;
    std::vector<float> input, row_bias, col_bias;
    DeviceBuffer d_input, d_row, d_col, d_output;

    explicit Workload(Shape s)
        : shape(s), input(s.element_count()), row_bias(s.rows), col_bias(s.cols),
          d_input(input.size()), d_row(row_bias.size()),
          d_col(col_bias.size()), d_output(input.size())
    {
        if (input.empty())
            return;

        std::mt19937 rng(42);
        std::uniform_int_distribution<int> values(-1024, 1024);
        auto fill_random = [&](std::vector<float>& buffer) {
            for (float& value : buffer)
                value = values(rng) / 32.0f;  // These FP32 inputs and sums are exact.
        };
        fill_random(input);
        fill_random(row_bias);
        fill_random(col_bias);

        upload(d_input, input);
        upload(d_row, row_bias);
        upload(d_col, col_bias);
    }

    static void upload(DeviceBuffer& dst, const std::vector<float>& src)
    {
        check_runtime(cudaMemcpy(dst.data, src.data(), src.size() * sizeof(float),
                                 cudaMemcpyHostToDevice));
    }
};

// Broadcast kernels and launch
__global__ void broadcast_add_2d(const float* input, const float* row_bias,
                                 const float* col_bias, float* output, Shape shape)
{
    const int col = blockIdx.x * blockDim.x + threadIdx.x;
    const int row = blockIdx.y * blockDim.y + threadIdx.y;
    if (row >= shape.rows || col >= shape.cols)
        return;

    const auto i = static_cast<std::size_t>(row) * shape.cols + col;
    output[i] = input[i] + row_bias[row] + col_bias[col];
}

__global__ void broadcast_add_grid_stride(const float* input, const float* row_bias,
                                          const float* col_bias, float* output, Shape shape)
{
    const int start_col = blockIdx.x * blockDim.x + threadIdx.x;
    const int start_row = blockIdx.y * blockDim.y + threadIdx.y;

    const int col_stride = gridDim.x * blockDim.x;
    const int row_stride = gridDim.y * blockDim.y;

    for (int row = start_row; row < shape.rows; row += row_stride) {
        for (int col = start_col; col < shape.cols; col += col_stride) {
            const auto i = static_cast<std::size_t>(row) * shape.cols + col;
            output[i] = input[i] + row_bias[row] + col_bias[col];
        }
    }
}

dim3 conventional_grid(Shape shape)
{
    const unsigned blocks_x = shape.cols / block.x + (shape.cols % block.x != 0);
    const unsigned blocks_y = shape.rows / block.y + (shape.rows % block.y != 0);
    return dim3(blocks_x, blocks_y);
}

void launch(const Case& config, const Workload& w)
{
    if (w.shape.element_count() == 0)
        return;

    if (config.kernel == Kernel::conventional)
        broadcast_add_2d<<<conventional_grid(w.shape), block>>>(
            w.d_input.data, w.d_row.data,
            w.d_col.data, w.d_output.data, w.shape);
    else
        broadcast_add_grid_stride<<<config.grid, block>>>(
            w.d_input.data, w.d_row.data,
            w.d_col.data, w.d_output.data, w.shape);
    check_runtime(cudaGetLastError());
}

// Correctness tests
bool validate(const Case& config, const Workload& w)
{
    std::vector<float> actual(w.shape.element_count());
    const auto bytes = actual.size() * sizeof(float);
    if (bytes)
        check_runtime(cudaMemset(w.d_output.data, 0xff, bytes));  // FP32 NaN sentinel.

    launch(config, w);
    if (actual.empty())
        return true;

    check_runtime(cudaDeviceSynchronize());
    check_runtime(cudaMemcpy(actual.data(), w.d_output.data, bytes, cudaMemcpyDeviceToHost));

    std::size_t mismatches = 0;
    for (int row = 0; row < w.shape.rows; ++row)
    {
        for (int col = 0; col < w.shape.cols; ++col)
        {
            const auto i = static_cast<std::size_t>(row) * w.shape.cols + col;
            const float expected = w.input[i] + w.row_bias[row] + w.col_bias[col];
            if (actual[i] != expected)
            {
                if (mismatches == 0)
                    std::fprintf(stderr, "%s [%d,%d] at (%d,%d): expected %g, got %g\n",
                                 config.name, w.shape.rows, w.shape.cols, row, col,
                                 expected, actual[i]);
                ++mismatches;
            }
        }
    }
    return mismatches == 0;
}

bool run_tests()
{
    const Shape shapes[] = {{1, 1}, {1, 33}, {17, 1}, {16, 32},
                            {17, 35}, {257, 513}, {0, 7}, {5, 0}};
    const Case cases[] = {{"A", Kernel::conventional, {}},
                          {"B (1x1)", Kernel::grid_stride, {1, 1}},
                          {"B (2x3)", Kernel::grid_stride, {2, 3}}};
    bool all_passed = true;
    for (Shape shape : shapes)
    {
        Workload w(shape);
        for (const Case& config : cases)
        {
            const bool passed = validate(config, w);
            std::printf("[%d,%d] %-8s %s\n", shape.rows, shape.cols, config.name,
                        passed ? "PASS" : "FAIL");
            all_passed &= passed;
        }
    }
    return all_passed;
}

float measure_batch_us(const Case& config, const Workload& w,
                       cudaEvent_t start, cudaEvent_t stop, int launches_per_batch = 10)
{
    check_runtime(cudaEventRecord(start));
    for (int i = 0; i < launches_per_batch; ++i) {
        launch(config, w);
    }
    check_runtime(cudaEventRecord(stop));
    check_runtime(cudaEventSynchronize(stop));

    float elapsed_ms = 0.0f;
    check_runtime(cudaEventElapsedTime(&elapsed_ms, start, stop));
    return elapsed_ms * 1000.0f / launches_per_batch;
}

bool run_benchmark()
{
    Workload w({4096, 4096});
    const Case cases[] = {{"A", Kernel::conventional, {}},
                          {"B1", Kernel::grid_stride, {256, 512}},
                          {"B2", Kernel::grid_stride, {1, 1}},
                          {"B3", Kernel::grid_stride, {8, 8}},
                          {"B4", Kernel::grid_stride, {16, 16}}};
    Event start, stop;
    float baseline_us = 0;
    std::printf("Case  Median (us)  Speedup vs A\n");
    for (const Case& config : cases)
    {
        if (!validate(config, w))
            return false;
        for (int i = 0; i < 5; ++i)
            launch(config, w);
        check_runtime(cudaDeviceSynchronize());

        std::array<float, 5> samples;
        for (float& us : samples)
            us = measure_batch_us(config, w, start.handle, stop.handle);
        std::sort(samples.begin(), samples.end());
        const float median_us = samples[samples.size() / 2];
        if (config.kernel == Kernel::conventional)
            baseline_us = median_us;
        std::printf("%-4s  %10.3f  %10.2fx\n", config.name, median_us, baseline_us / median_us);
    }
    return true;
}

int main(int argc, char** argv)
{
    const std::string mode = argc == 2 ? argv[1] : "";
    if (mode != "--test" && mode != "--benchmark")
    {
        std::fprintf(stderr, "Usage: %s --test | --benchmark\n", argv[0]);
        return EXIT_FAILURE;
    }

    try
    {
        const bool passed = mode == "--test" ? run_tests() : run_benchmark();
        return passed ? EXIT_SUCCESS : EXIT_FAILURE;
    }
    catch (const std::exception& error)
    {
        std::fprintf(stderr, "%s\n", error.what());
        return EXIT_FAILURE;
    }
}
