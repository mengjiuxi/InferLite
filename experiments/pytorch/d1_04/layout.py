import torch


def print_layout(label: str, tensor: torch.Tensor) -> None:
    print(
        f"{label:<24} storage_ptr={tensor.untyped_storage().data_ptr():#x}  "
        f"stride={tensor.stride()}  contiguous={tensor.is_contiguous()}"
    )


def main() -> None:
    x = torch.arange(
        12,
        dtype=torch.float32,
        device="cuda"
    ).reshape(3, 4)
    print_layout("x", x)

    y = x.transpose(0, 1)
    print_layout("y = x.transpose(0, 1)", y)

    z = x[1:, 1::2]
    print_layout("z = x[1:, 1::2]", z)

    # Keep the results alive so separate allocations have distinct pointers.
    x_flat = x.reshape(12)
    print_layout("x.reshape(12)", x_flat)

    y_flat = y.reshape(12)
    print_layout("y.reshape(12)", y_flat)

    z_flat = z.view(-1)
    print_layout("z.view(-1)", z_flat)

    y_contiguous = y.contiguous()
    print_layout("y.contiguous()", y_contiguous)

    y_clone = y.clone()
    print_layout("y.clone()", y_clone)

    x_contiguous = x.contiguous()
    print_layout("x.contiguous()", x_contiguous)


if __name__ == "__main__":
    main()
