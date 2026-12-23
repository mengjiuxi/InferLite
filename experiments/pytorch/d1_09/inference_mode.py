from statistics import mean, median, stdev

import torch
from torch import nn


MODES = (
    ("Grad enabled", torch.enable_grad),
    ("No grad", torch.no_grad),
    ("Inference", torch.inference_mode),
)


def tensor_semantics() -> None:
    source = torch.tensor([2.0, 3.0], requires_grad=True)
    print("| Mode | is_inference() | requires_grad | grad_fn | _version |")
    print("| --- | --- | --- | --- | --- |")
    for name, mode in MODES:
        with mode():
            result = source.square()
        try:
            version = result._version
        except RuntimeError:
            if not result.is_inference():
                raise
            version = "unavailable"
        grad_fn = type(result.grad_fn).__name__ if result.grad_fn else None
        print(f"| {name} | {result.is_inference()} | {result.requires_grad} | {grad_fn} | {version} |")

    # Multiplication needs the value of the constant to compute the weight gradient.
    with torch.no_grad():
        constant = source.square()
    with torch.inference_mode():
        inference_constant = source.square()
    clone = inference_constant.clone()
    assert not clone.is_inference()
    print(f"Clone outside inference mode: is_inference() = {clone.is_inference()}, _version = {clone._version}")

    for name, operand in (
        ("No grad", constant),
        ("Inference", inference_constant),
        ("Clone outside inference mode", clone),
    ):
        weight = torch.ones_like(source, requires_grad=True)
        try:
            product = weight * operand
        except RuntimeError as error:
            if not operand.is_inference() or "cannot be saved for backward" not in str(error):
                raise
            print(f"{name} multiplication failed during forward: {error}")
        else:
            assert not operand.is_inference()
            product.sum().backward()
            torch.testing.assert_close(weight.grad, operand)
            print(f"{name} multiplication: weight.grad = {weight.grad.tolist()}")


def forward_block(model, x, calls):
    for _ in range(calls):
        output = model(x)
        del output


def memory_mib(model, x):
    torch.cuda.synchronize()
    baseline = torch.cuda.memory_allocated()
    torch.cuda.reset_peak_memory_stats()
    output = model(x)
    torch.cuda.synchronize()
    live = torch.cuda.memory_allocated() - baseline
    peak = torch.cuda.max_memory_allocated() - baseline
    del output
    return live / 2**20, peak / 2**20


def latency_us(model, x, calls):
    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    # Initialize the events before timing the block.
    # PyTorch initialises CUDA events lazily on first use
    start.record()
    end.record()
    end.synchronize()
    # end of warmup the record event, start actual measurement
    start.record()
    forward_block(model, x, calls)
    end.record()
    end.synchronize()
    return start.elapsed_time(end) * 1000 / calls


def benchmark() -> None:
    torch.manual_seed(42)
    model = nn.Sequential(
        nn.Linear(1024, 2048),
        nn.GELU(),
        nn.Linear(2048, 1024),
        nn.GELU(),
        nn.Linear(1024, 1024),
    ).to(device="cuda", dtype=torch.float32).eval()
    warmup, blocks, calls = 30, 9, 100
    print(f"\n{torch.cuda.get_device_name()} | PyTorch {torch.__version__} | FP32")
    print(f"{warmup} warm-ups per mode and batch, {blocks} timed blocks of {calls} forwards")
    print("Each sample is CUDA-event elapsed time per forward, including any GPU idle gaps.")
    print("| Batch | Mode | Extra live MiB | Extra peak MiB | Mean µs | Median µs | Sample SD µs |")
    print("| --- | --- | ---: | ---: | ---: | ---: | ---: |")
    for batch in (1, 256):
        x = torch.randn(batch, 1024, device="cuda", dtype=torch.float32)
        with torch.enable_grad():
            reference = model(x).detach()
        for _, mode in MODES:
            with mode():
                output = model(x)
                torch.testing.assert_close(output, reference, rtol=0, atol=0)
                del output
                forward_block(model, x, warmup)
        del reference

        memory = {}
        samples = {name: [] for name, _ in MODES}
        for name, mode in MODES:
            with mode():
                memory[name] = memory_mib(model, x)

        # Rotate modes so each occupies every position equally often.
        for block in range(blocks):
            offset = block % len(MODES)
            for name, mode in MODES[offset:] + MODES[:offset]:
                with mode():
                    samples[name].append(latency_us(model, x, calls))
        for name, _ in MODES:
            live, peak = memory[name]
            times = samples[name]
            print(
                f"| {batch} | {name} | {live:.4f} | {peak:.4f} | "
                f"{mean(times):.2f} | {median(times):.2f} | {stdev(times):.2f} |"
            )


if __name__ == "__main__":
    tensor_semantics()
    benchmark()

