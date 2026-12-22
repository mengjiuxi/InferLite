import torch

def print_property(tensor, name):
    print(f"{name}:")
    print(f"  Shape: {tensor.shape}")
    print(f"  Requires Grad: {tensor.requires_grad}")
    print(f"  Is Leaf: {tensor.is_leaf}")
    print(f"  Grad Function: {tensor.grad_fn}")

x = torch.randn(4, dtype=torch.float32, device="cuda")
w = torch.randn(4, dtype=torch.float32, device="cuda", requires_grad=True)
b = torch.randn(4, dtype=torch.float32, device="cuda", requires_grad=True)

z = x * w
y = z + b
loss = y.square().sum()

print_property(x, "x")
print_property(w, "w")
print_property(b, "b")
print_property(z, "z")
print_property(y, "y")

z.retain_grad()
loss.backward()

print(f"x.grad: {x.grad}")
print(f"w.grad: {w.grad}")
print(f"b.grad: {b.grad}")

assert x.grad is None
torch.testing.assert_close(w.grad, 2 * y * x)
torch.testing.assert_close(b.grad, 2 * y)

print(z.grad)

cpu_tensor = torch.randn(4, dtype=torch.float32, device="cpu", requires_grad=True)
print(f"CPU is_leaf: {cpu_tensor.is_leaf}")
print(f"CPU grad_fn: {cpu_tensor.grad_fn}")

gpu_tensor = cpu_tensor.to("cuda")
print(f"GPU is_leaf: {gpu_tensor.is_leaf}")
print(f"GPU grad_fn: {gpu_tensor.grad_fn}")
