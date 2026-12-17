import torch

def main() -> None:
    x = torch.arange(
        12,
        dtype=torch.float32,
        device="cuda"
    ).reshape(3, 4)

    print("x:", x)
    print(f"x.shape: {x.shape}")
    print(f"x.stride(): {x.stride()}")
    print(f"x.storage_offset(): {x.storage_offset()}")
    print(f"x.data_ptr(): {x.data_ptr()}")
    print(f"x.untyped_storage().data_ptr(): {x.untyped_storage().data_ptr()}")
    print(f"torch.tensor.is_contiguous(x): {x.is_contiguous()}")

    y = x.transpose(0, 1)

    print("y:", y)
    print(f"y.shape: {y.shape}")
    print(f"y.stride(): {y.stride()}")
    print(f"y.storage_offset(): {y.storage_offset()}")
    print(f"y.data_ptr(): {y.data_ptr()}")
    print(f"y.untyped_storage().data_ptr(): {y.untyped_storage().data_ptr()}")
    print(f"torch.tensor.is_contiguous(y): {y.is_contiguous()}")

    z = x[1:, 1::2]

    print(f"z.shape: {z.shape}")
    print(f"z.stride(): {z.stride()}")
    print(f"z.storage_offset(): {z.storage_offset()}")
    print(f"z.data_ptr(): {z.data_ptr()}")
    print(f"z.untyped_storage().data_ptr(): {z.untyped_storage().data_ptr()}")
    print(f"torch.tensor.is_contiguous(z): {z.is_contiguous()}")

    offset = (z.shape[0] - 1) * z.stride()[0] + (z.shape[1] - 1) * z.stride()[1]
    expected_address = z.data_ptr() + z.element_size() * offset
    # or, start from the underlying storage pointer
    # expect_address = (z.untyped_storage().data_ptr() + z.element_size() * (offset + z.storage_offset()))
    actual_address = z[-1, -1].data_ptr()
    assert actual_address == expected_address

    w = z.contiguous()

    print("z:", z)
    print("w:", w)

    print(f"z strides: {z.stride()}")
    print(f"w strides: {w.stride()}")

    print(f"z storage offset: {z.storage_offset()}")
    print(f"w storage offset: {w.storage_offset()}")

    print(f"z storage pointer: {z.untyped_storage().data_ptr()}")
    print(f"w storage pointer: {w.untyped_storage().data_ptr()}")

    assert torch.equal(z, w)

if __name__ == "__main__":
    main()