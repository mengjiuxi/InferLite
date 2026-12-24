import torch


@torch.no_grad()
def run_case(*, use_record_stream: bool) -> None:
    default = torch.cuda.default_stream()
    side = torch.cuda.Stream(device=default.device)
    complete = torch.cuda.Event()
    with torch.cuda.stream(default):
        x = torch.ones(4096, 4096, device=default.device, dtype=torch.float32)
        w = torch.ones_like(x)
        original_address = x.data_ptr()

        side.wait_stream(default)
        with torch.cuda.stream(side):
            y = torch.mm(x, w)
            complete.record()

        if use_record_stream:
            x.record_stream(side)
            strategy = "`record_stream()`"
        else:
            # Order any writes to recycled storage after the multiply.
            default.wait_stream(side)
            strategy = "Explicit stream dependency"
        del x

        before = complete.query()
        replacement = torch.empty_like(w)
        after = complete.query()
        replacement.zero_()
        reused = replacement.data_ptr() == original_address

        torch.cuda.synchronize(default.device)
        correct = (y == 4096).all().item()
        print(f"| {strategy} | {reused} | {before} → {after} | {correct} |")
        if not correct:
            raise AssertionError(f"{strategy}: expected every element of y to equal 4096")


if __name__ == "__main__":
    print(f"{torch.cuda.get_device_name()} | PyTorch {torch.__version__}")
    print("| Lifetime management | Address reused? | Side complete before → after allocation | Correct result? |")
    print("| --- | --- | --- | --- |")
    run_case(use_record_stream=True)
    run_case(use_record_stream=False)
