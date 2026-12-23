import torch
from torch import nn

def main(device: str = "cuda") -> None:
    torch.manual_seed(42)
    model = nn.Sequential(
        nn.Linear(8, 8),
        nn.BatchNorm1d(8),
        nn.Dropout(p=0.5),
    ).to(device)
    x = torch.randn(128, 8, device=device)
    batch_norm = model[1]

    for case, training, enabled in (
        ("A", True, True),
        ("B", False, True),
        ("C", True, False),
        ("D", False, False),
    ):
        model.train(training)
        print(f"\nCase {case} (gradient recording enabled={enabled})")
        for module in model.modules():
            print(f"  {type(module).__name__}.training = {module.training}")

        before = batch_norm.num_batches_tracked.item()
        with torch.set_grad_enabled(enabled):
            y1 = model(x)
            after_first = batch_norm.num_batches_tracked.item()
            y2 = model(x)
        after_second = batch_norm.num_batches_tracked.item()

        print(f"  Outputs equal = {torch.equal(y1, y2)}")
        print(f"  num_batches_tracked = {before} -> {after_first} -> {after_second}")
        for name, y in (("y1", y1), ("y2", y2)):
            print(f"  {name}.requires_grad = {y.requires_grad}, grad_fn = {y.grad_fn}")

        if case == "B":
            y1.square().mean().backward()
            print(f"  Linear weight gradient norm = {model[0].weight.grad.norm().item():.6f}")


if __name__ == "__main__":
    main()
