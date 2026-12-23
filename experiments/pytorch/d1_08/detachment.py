import torch


def inspect(name: str, tensor: torch.Tensor) -> None:
    print(
        f"{name}: storage={tensor.untyped_storage().data_ptr():#x}, "
        f"requires_grad={tensor.requires_grad}, is_leaf={tensor.is_leaf}, "
        f"grad_fn={tensor.grad_fn}"
    )


def modify_and_report_versions(a: torch.Tensor, b: torch.Tensor) -> None:
    # _version is an internal diagnostic attribute.
    print(f"Before b.add_(1): a._version={a._version}, b._version={b._version}")
    b.add_(1)
    print(f"After  b.add_(1): a._version={a._version}, b._version={b._version}")


print("A — Storage and differentiation")
w = torch.randn(8, device="cuda", dtype=torch.float32, requires_grad=True)
a = w * 2
b = a.detach()
c = a.clone()
d = a.detach().clone()

for name, tensor in (("w", w), ("a", a), ("b", b), ("c", c), ("d", d)):
    inspect(name, tensor)

loss = (b + c).sum()
loss.backward()
# Only c has a gradient path to w. Each c[i] contributes 2 to w.grad[i].
torch.testing.assert_close(w.grad, torch.full_like(w, 2))
print(f"w.grad = {w.grad.tolist()}")

print("\nB — Mutating a detached alias")
w.grad = None
a = w * 2
loss = a.square().sum()
b = a.detach()
modify_and_report_versions(a, b)
try:
    loss.backward()
except RuntimeError as error:
    if "modified by an inplace operation" not in str(error):
        raise
    print(f"Expected backward error: {error}")
else:
    raise AssertionError("Backward succeeded after its saved activation was modified")

print("\nC — Mutating a detached clone")
w.grad = None
a = w * 2
loss = a.square().sum()
b = a.detach().clone()
modify_and_report_versions(a, b)
loss.backward()
torch.testing.assert_close(w.grad, 8 * w.detach())
print("Backward succeeded and w.grad equals 8 * w.")
