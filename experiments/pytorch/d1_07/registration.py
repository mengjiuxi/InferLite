import torch

class ManualLinear(torch.nn.Module):
    def __init__(self, in_features, out_features):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.weight = torch.nn.Parameter(torch.randn(out_features, in_features))
        self.bias = torch.nn.Parameter(torch.randn(out_features))

    def forward(self, x):
        return torch.matmul(x, self.weight.t()) + self.bias

model = ManualLinear(4, 2)
x = torch.randn(3, 4)

# inspect the registered parameters
for name, param in model.named_parameters():
    print(f"Parameter name: {name}, shape: {param.shape}, Dtype: {param.dtype}, device: {param.device}, requires_grad: {param.requires_grad}")


print(model.__dict__.keys())
print(model._parameters.keys())
print(model._modules.keys())

y = model(x)


expected = torch.nn.functional.linear(x, model.weight, model.bias)
torch.testing.assert_close(y, expected)

a = torch.randn(3, 4)
print(type(a))
b = torch.nn.Parameter(a)
print(f"a.data_ptr() == b.data_ptr(): {a.data_ptr() == b.data_ptr()}")
print(f"a.requires_grad: {a.requires_grad}, b.requires_grad: {b.requires_grad}")

# catch invalid parameter replacement
try:
    model.weight = torch.randn(2, 4)
# catch the resuling TypeError
except TypeError as e:
    print(f"Caught exception: {type(e).__name__}: {e}")
