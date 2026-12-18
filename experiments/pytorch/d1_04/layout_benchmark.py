import torch
from statistics import median


def benchmark(operation, warmup=20, iterations=100, trials=5):
    for _ in range(warmup):
        operation()

    torch.cuda.synchronize()

    samples = []

    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)

    for _ in range(trials):
        start.record()

        for _ in range(iterations):
            operation()

        end.record()
        end.synchronize()

        elapsed_ms = start.elapsed_time(end)

        samples.append(elapsed_ms * 1000 / iterations)

    return samples

def main() -> None:
    torch.manual_seed(42)

    x = torch.randint(
        0, 16,
        (4096, 4096),
        dtype=torch.int32,
        device="cuda"
    ).to(torch.float32)

    y = x.transpose(0, 1)

    torch.cuda.synchronize()

    allocated_before = torch.cuda.memory_allocated()

    z = y.contiguous()

    torch.cuda.synchronize()

    allocated_after = torch.cuda.memory_allocated()

    print(f"y strides: {y.stride()}")
    print(f"z strides: {z.stride()}")

    print(
        "Additional allocated memory:",
        (allocated_after - allocated_before) / 1024**2,
        "MiB"
    )

    assert torch.equal(y, z)

    # Preallocate reduction outputs.
    out_y = torch.empty(y.shape[0], device="cuda",
                        dtype=torch.float32)

    out_z = torch.empty(z.shape[0], device="cuda",
                        dtype=torch.float32)

    torch.sum(y, dim=1, out=out_y)
    torch.sum(z, dim=1, out=out_z)

    assert torch.equal(out_y, out_z)

    copy_times = benchmark(
        lambda: y.contiguous()
    )

    strided_times = benchmark(
        lambda: torch.sum(y, dim=1, out=out_y)
    )

    contiguous_times = benchmark(
        lambda: torch.sum(z, dim=1, out=out_z)
    )

    print("\nRaw samples (us):")
    print("Copy:", copy_times)
    print("Strided reduction:", strided_times)
    print("Contiguous reduction:", contiguous_times)

    print("\nMedian time per operation:")
    print(f"Copy:                 {median(copy_times):.3f} us")
    print(f"Strided reduction:    {median(strided_times):.3f} us")
    print(f"Contiguous reduction: {median(contiguous_times):.3f} us")


if __name__ == "__main__":
    main()