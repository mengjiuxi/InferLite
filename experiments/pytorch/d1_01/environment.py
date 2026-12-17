import sys
import torch


def main() -> None:
    print("=== PyTorch Environment Verification ===")

    print(f"Python version: {sys.version}")
    print(f"PyTorch version: {torch.__version__}")
    print(f"PyTorch CUDA build: {torch.version.cuda}")
    print(f"CUDA available: {torch.cuda.is_available()}")

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable")

    print(f"GPU count: {torch.cuda.device_count()}")
    print(f"GPU name: {torch.cuda.get_device_name(0)}")
    print(f"Compute capability: {torch.cuda.get_device_capability(0)}")
    print(f"Compiled architectures: {torch.cuda.get_arch_list()}")

    print("\n=== CUDA Smoke Test ===")

    x = torch.ones(
        (2, 3),
        dtype=torch.float32,
        device="cuda:0"
    )

    y = x + x

    torch.cuda.synchronize()

    expected = torch.full(
        (2, 3),
        2.0,
        dtype=torch.float32,
        device="cpu"
    )

    assert y.is_cuda
    assert y.shape == expected.shape
    assert y.dtype == expected.dtype
    assert torch.equal(y.cpu(), expected)

    print(f"Input:\n{x}")
    print(f"Output:\n{y}")
    print("\nPyTorch CUDA smoke test: PASS")


if __name__ == "__main__":
    main()