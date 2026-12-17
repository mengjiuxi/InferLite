import torch


def inspect_tensor(name: str, tensor: torch.Tensor) -> None:
    print(f"{name}:")
    print(f"  Shape: {tensor.shape}")
    print(f"  Rank: {tensor.dim()}")
    print(f"  Number of elements: {tensor.numel()}")
    print(f"  Dtype: {tensor.dtype}")
    print(f"  Device: {tensor.device}")
    print(f"  Element size: {tensor.element_size()}")
    print(f"  Logical payload size: {tensor.numel() * tensor.element_size()} bytes")
    print(f"  Layout: {tensor.layout}")
    print(f"  Strides: {tensor.stride()}")
    print(f"  Storage offset: {tensor.storage_offset()}")
    print(f"  Contiguity: {tensor.is_contiguous()}")


def main() -> None:
    print("=== PyTorch Tensor Basics ===")

    scalar = torch.tensor(3.14, dtype=torch.float32, device="cpu")
    vector = torch.tensor([1, 2, 3, 4, 5], dtype=torch.int32, device="cpu")
    matrix = torch.tensor([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]], dtype=torch.float32, device="cpu")
    batch = torch.ones((2, 3, 4), dtype=torch.float32, device="cpu")
    empty = torch.empty((0, 3), dtype=torch.float32, device="cpu")
    gpu_matrix = torch.tensor([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]], dtype=torch.float32, device="cuda:0")
    gpu_half = torch.tensor([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]], dtype=torch.float16, device="cuda:0")

    # Inspect each tensor
    inspect_tensor("scalar", scalar)
    inspect_tensor("vector", vector)
    inspect_tensor("matrix", matrix)
    inspect_tensor("batch", batch)
    inspect_tensor("empty", empty)
    inspect_tensor("gpu_matrix", gpu_matrix)
    inspect_tensor("gpu_half", gpu_half)

if __name__ == "__main__":
    main()