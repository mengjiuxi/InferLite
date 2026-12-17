import torch


def report_memory(label: str) -> None:
    allocated = torch.cuda.memory_allocated()
    reserved = torch.cuda.memory_reserved()

    mib = 1024 ** 2

    print(f"\n{label}")
    print(f"  Allocated: {allocated / mib:.4f} MiB")
    print(f"  Reserved:  {reserved / mib:.4f} MiB")


def main() -> None:
    torch.cuda.init()
    torch.cuda.empty_cache()

    report_memory("Baseline")

    x = torch.zeros(
        (4096, 4096),
        dtype=torch.float32,
        device="cuda"
    )


    torch.cuda.synchronize()

    report_memory("After allocating x")

    y = x[0, 10:14]
    # print the data and storage pointers of x and y
    print(f"x data pointer: {x.data_ptr()}")
    print(f"x storage pointer: {x.storage().data_ptr()}")
    print(f"y data pointer: {y.data_ptr()}")
    print(f"y storage pointer: {y.storage().data_ptr()}")

    # report GPU memory usage after slicing
    torch.cuda.synchronize()
    report_memory("After slicing y from x")

    # delete x and report GPU memory usage
    del x
    torch.cuda.synchronize()
    report_memory("After deleting x")

    # create z = y.clone() and report GPU memory usage
    z = y.clone()
    torch.cuda.synchronize()
    report_memory("After cloning y to z")

    # delete y and report GPU memory usage
    del y
    torch.cuda.synchronize()
    report_memory("After deleting y")

    # delete z and report GPU memory usage
    del z
    torch.cuda.synchronize()
    report_memory("After deleting z")

    # call torch.cuda.empty_cache() and report GPU memory usage
    torch.cuda.empty_cache()
    torch.cuda.synchronize()
    report_memory("After calling torch.cuda.empty_cache()")

if __name__ == "__main__":
    main()