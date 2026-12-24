import time

import torch


def measure_completion(x: torch.Tensor, w: torch.Tensor) -> None:
    done = torch.cuda.Event()
    done.record()  # Create the underlying CUDA event before timing its reuse.
    torch.cuda.synchronize()

    start_ns = time.perf_counter_ns()
    y = torch.mm(x, w)
    returned_ns = time.perf_counter_ns()
    done.record()
    complete_before = done.query()
    shape, device, ptr = y.shape, y.device, y.data_ptr()
    done.synchronize()
    synced_ns = time.perf_counter_ns()
    complete_after = done.query()

    print(f"y.shape = {shape}, y.device = {device}, y.data_ptr() = {ptr:#x}")
    print("| Metric | Measurement |")
    print("| --- | ---: |")
    print(f"| Host `torch.mm()` call duration | {(returned_ns - start_ns) / 1000:.2f} µs |")
    print(f"| Total duration from submission to synchronisation | {(synced_ns - start_ns) / 1000:.2f} µs |")
    print(f"| Event complete before synchronisation | {complete_before} |")
    print(f"| Event complete after synchronisation | {complete_after} |")


def check_dependency(x: torch.Tensor, w: torch.Tensor) -> None:
    y = torch.mm(x, w)
    z = torch.relu(y)

    reference_y = torch.mm(x, w)
    torch.cuda.synchronize()
    reference_z = torch.relu(reference_y)
    torch.cuda.synchronize()
    torch.testing.assert_close(z, reference_z, rtol=0, atol=0)
    print("Dependent ReLU output matched the synchronised reference exactly.")


@torch.no_grad()
def main() -> None:
    torch.manual_seed(42)
    x = torch.randn(4096, 4096, device="cuda", dtype=torch.float32)
    w = torch.randn_like(x)
    print(f"{torch.cuda.get_device_name()} | PyTorch {torch.__version__}")
    for _ in range(10):
        torch.mm(x, w)
    measure_completion(x, w)
    check_dependency(x, w)


if __name__ == "__main__":
    main()
