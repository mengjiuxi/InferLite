import torch

device = "cuda" if torch.cuda.is_available() else "cpu"
w = torch.randn(4, dtype=torch.float32, device=device, requires_grad=True)
a = w * 2
p = a.square()
q = a * 3
loss = (p + q).sum()
a.retain_grad()

loss.backward()

torch.testing.assert_close(a.grad, 2 * a.detach() + 3)
torch.testing.assert_close(w.grad, 8 * w.detach() + 6)

w_grad_original = w.grad.clone()
aa = w * 2
pp = aa.square()
qq = aa * 3
losss = (pp + qq).sum()
losss.backward()

torch.testing.assert_close(w.grad, 2 * w_grad_original)

w.grad = None
a = w * 2
p = a.square()
q = a * 3
loss = (p + q).sum()
loss.backward()
torch.testing.assert_close(w.grad, w_grad_original)

y = w * 2
w.grad = None
try:
    y.backward()
except RuntimeError as err:
    print(f"y.backward() with y.shape={y.shape}: {err}")

upstream = y.new_tensor([1, 2, 3, 4])
y.backward(gradient=upstream)
torch.testing.assert_close(w.grad, 2 * upstream)
print(f"Verified w.grad = {w.grad.tolist()}")

