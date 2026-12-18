import torch

def print_tensor_properties(tensor, name):
    print(f"{name}:")
    print(f"  Shape: {tensor.shape}")
    print(f"  Stride: {tensor.stride()}")
    print(f"  Numel: {tensor.numel()}")
    print(f"  Element Size: {tensor.element_size()}")
    print(f"  Storage Size: {tensor.untyped_storage().nbytes()}")
    print(f"  Data Pointer: {tensor.untyped_storage().data_ptr()}")

def main():
    bias = torch.arange(4096, dtype=torch.float32, device="cuda")

    expanded = bias.expand(4096, 4096)
    torch.cuda.memory_allocated()
    torch.cuda.memory_reserved()

    repeated = bias.repeat(4096, 1)
    torch.cuda.memory_allocated()
    torch.cuda.memory_reserved()

    print_tensor_properties(bias, "bias")
    print_tensor_properties(expanded, "expanded")
    print_tensor_properties(repeated, "repeated")

if __name__ == "__main__":
    main()