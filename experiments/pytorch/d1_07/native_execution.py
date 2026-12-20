import torch
from torch import nn

# create two compatible FP32 cuda matrices
x = torch.randn(3, 4, dtype=torch.float32, device="cuda")
w = torch.randn(4, 2, dtype=torch.float32, device="cuda")
y = torch.mm(x, w)

reference = torch.ops.aten.mm.default(x, w)

torch.testing.assert_close(y, reference)

print("Device of x:", x.device)
print("Device of w:", w.device)
print("Device of y:", y.device)

print(torch._C._dispatch_keys(x))