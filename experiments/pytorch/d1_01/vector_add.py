import torch

def main() -> None:
    print("=== PyTorch Vector Addition ===")

    # list available GPUs
    if torch.cuda.is_available():
        print(f"Available GPUs: {torch.cuda.device_count()}")
        for i in range(torch.cuda.device_count()):
            print(f"GPU {i}: {torch.cuda.get_device_name(i)}")

    vector_a = torch.arange(0, 5.0, dtype=torch.float32)
    vector_b = torch.arange(5.0, 10.0, dtype=torch.float32)
    vector_a = vector_a.to("cuda:0")  # Move vector_a to GPU
    vector_b = vector_b.to("cuda:0")  # Move vector_b to GPU

    result = vector_a + vector_b  # Perform vector addition on GPU

    # Move the result back to CPU for printing
    result_cpu = result.cpu()

    print(f"Vector A: {vector_a}")
    print(f"Vector B: {vector_b}")
    print(f"Result (A + B): {result_cpu}")
    is_equal = torch.equal(result_cpu, torch.arange(5.0, 15.0, step=2.0, dtype=torch.float32))
    print(f"Result is correct: {is_equal}")

if __name__ == "__main__":
    main()