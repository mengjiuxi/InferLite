import time
from collections.abc import Callable
from statistics import median

import torch


def run_trial(
    x: torch.Tensor,
    w: torch.Tensor,
    done: torch.cuda.Event,
    operation: Callable[[torch.Tensor], object],
) -> tuple[int, bool, bool]:
    torch.cuda.synchronize()
    y = torch.mm(x, w)
    done.record()
    before = done.query()
    start_ns = time.perf_counter_ns()
    result = operation(y)
    elapsed_ns = time.perf_counter_ns() - start_ns
    after = done.query()
    torch.cuda.synchronize()
    del result  # Keep result cleanup outside the measured interval.
    return elapsed_ns, before, after


@torch.no_grad()
def main() -> None:
    torch.manual_seed(42)
    x = torch.randn(4096, 4096, device="cuda", dtype=torch.float32)
    w = torch.randn_like(x)
    done = torch.cuda.Event()
    operations = [
        ("y.shape", lambda y: y.shape),
        ("y.data_ptr()", lambda y: y.data_ptr()),
        ("y[0, 0].item()", lambda y: y[0, 0].item()),
        ("y[0, 0].cpu()", lambda y: y[0, 0].cpu()),
        ("torch.nonzero(y[0])", lambda y: torch.nonzero(y[0])),
    ]

    print(f"{torch.cuda.get_device_name()} | PyTorch {torch.__version__}")
    print("| Operation | Median host latency (µs) | Event complete before | Event complete after |")
    print("| --- | ---: | ---: | ---: |")
    for name, operation in operations:
        for _ in range(3):
            run_trial(x, w, done, operation)
        trials = [run_trial(x, w, done, operation) for _ in range(5)]
        durations, before, after = zip(*trials)
        print(
            f"| `{name}` | {median(durations) / 1000:.2f} "
            f"| {sum(before)}/{len(trials)} | {sum(after)}/{len(trials)} |"
        )


if __name__ == "__main__":
    main()
