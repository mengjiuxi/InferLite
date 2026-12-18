from statistics import median
from timeit import repeat

import torch

if __package__:
    from ..d1_04.layout_benchmark import benchmark
else:
    # Direct file execution puts only d1_06 on the project import path.
    import sys
    from pathlib import Path

    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from d1_04.layout_benchmark import benchmark


def measure(x, label, operation, *, same_dtype=False):
    torch.cuda.synchronize()
    baseline = torch.cuda.memory_allocated()
    torch.cuda.reset_peak_memory_stats()
    result = operation()
    live = torch.cuda.memory_allocated() - baseline
    peak = torch.cuda.max_memory_allocated() - baseline
    shares_storage = result.untyped_storage().data_ptr() == x.untyped_storage().data_ptr()
    del result

    if same_dtype:
        calls = 10_000
        latency_us = median(repeat(operation, number=calls, repeat=5)) * 1e6 / calls
        clock = "host"
    else:
        latency_us = median(benchmark(operation))
        clock = "CUDA"

    print(f"{label:18} {str(shares_storage):>7} {live / 2**20:10.1f} "
          f"{peak / 2**20:10.1f} {latency_us:11.3f} {clock:>6}")


def compare_errors(x):
    values = torch.tensor(
        [1.0, 1.001, 1.005, 2049.0, 65504.0, 100000.0, 1e-8],
        dtype=torch.float32, device=x.device,
    )
    print("\nFP32 input and recovered FP32 values")
    print(f"{'input':>14} {'via FP16':>14} {'abs error':>12} "
          f"{'via BF16':>14} {'abs error':>12}")
    half = values.to(torch.float16).to(torch.float32)
    bfloat = values.to(torch.bfloat16).to(torch.float32)
    for original, h, b in zip(values.tolist(), half.tolist(), bfloat.tolist()):
        print(f"{original:14.9g} {h:14.9g} {abs(original - h):12.5g} "
              f"{b:14.9g} {abs(original - b):12.5g}")

    print("\nRound-trip absolute error on the uniform [0, 1) benchmark input")
    for dtype in (torch.float16, torch.bfloat16):
        error = (x.to(dtype).to(torch.float32) - x).abs()
        print(f"{dtype}: mean {error.mean().item():.6g}, max {error.max().item():.6g}")


def main():
    torch.manual_seed(42)
    x = torch.rand((4096, 4096), dtype=torch.float32, device="cuda")
    print(f"{torch.cuda.get_device_name()} | PyTorch {torch.__version__} | "
          f"FP32 input {x.shape} ({x.untyped_storage().nbytes() / 2**20:.0f} MiB)")
    print("Extra allocated memory above the live input, median time per call")
    print(f"{'FP32 input to':18} {'aliases':>7} {'live MiB':>10} "
          f"{'peak MiB':>10} {'latency us':>11} {'clock':>6}")
    measure(x, "FP32", lambda: x.to(torch.float32), same_dtype=True)
    measure(x, "FP16", lambda: x.to(torch.float16))
    measure(x, "BF16", lambda: x.to(torch.bfloat16))
    measure(x, "FP16 -> FP32", lambda: x.to(torch.float16).to(torch.float32))
    compare_errors(x)


if __name__ == "__main__":
    main()
