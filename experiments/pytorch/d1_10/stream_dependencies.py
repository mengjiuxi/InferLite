import torch


@torch.no_grad()
def check_dependency(*, use_event: bool) -> None:
    default = torch.cuda.default_stream()
    with torch.cuda.stream(default):
        x = torch.randn(4096, 4096, device=default.device)
        w = torch.randn_like(x)
        side = torch.cuda.Stream(device=default.device)
        ready = torch.cuda.Event() if use_event else None

        side.wait_stream(default)
        print(f"Before side context: {torch.cuda.current_stream()}")
        with torch.cuda.stream(side):
            print(f"Inside side context: {torch.cuda.current_stream()}")
            y = torch.mm(x, w)
            if ready is not None:
                ready.record()
        restored = torch.cuda.current_stream()
        print(f"After side context:  {restored}")
        assert restored == default

        if ready is None:
            default.wait_stream(side)
        else:
            default.wait_event(ready)
        z = torch.relu(y)

        reference_y = torch.mm(x, w)
        reference_z = torch.relu(reference_y)
        # The default stream has joined the side work. Keep all tensors in
        # scope through this final wait so their storage cannot be recycled.
        default.synchronize()
        torch.testing.assert_close(z, reference_z)
        print("ReLU output matched the single-stream reference.")


if __name__ == "__main__":
    torch.manual_seed(42)
    print("A. Stream-based dependency")
    check_dependency(use_event=False)
    print("B. Event-based dependency")
    check_dependency(use_event=True)
