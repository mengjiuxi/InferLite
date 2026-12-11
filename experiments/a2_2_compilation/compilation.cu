__host__ __device__
float square(float x)
{
    return x * x;
}

__global__ void gpu_compute(float* result, float x)
{
    result[0] = square(x);
}

int main()
{
    volatile float input = 3.0f;
    volatile float result = square(input);

    return result == 9.0f ? 0 : 1;
}
