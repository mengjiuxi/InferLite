import torch


def measure(retain_graph: bool) -> None:
    w = torch.randn(4096, 4096, device="cuda", dtype=torch.float32, requires_grad=True)
    baseline = torch.cuda.memory_allocated()

    def report(checkpoint: str) -> None:
        delta = torch.cuda.memory_allocated() - baseline
        print(f"{checkpoint:<20} {delta:+12,d} bytes ({delta / 2**20:+.4f} MiB)")

    print(f"\nretain_graph={retain_graph}")
    print(f"Baseline after allocating w: {baseline:,} bytes ({baseline / 2**20:.4f} MiB)")
    print("Change from baseline:")
    report("After allocating w")
    loss = (w * 2).square().sum()
    report("After forward")
    loss.backward(retain_graph=retain_graph)
    report("After backward")
    w.grad = None
    report("After w.grad = None")
    del loss
    report("After deleting loss")


if __name__ == "__main__":
    measure(retain_graph=False)
    measure(retain_graph=True)
