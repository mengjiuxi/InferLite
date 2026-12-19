import torch

class SimpleModel(torch.nn.Module):
    def __init__(self, in_features, out_features):
        super().__init__()
        self.input_size = in_features
        self.output_size = out_features
        self.linear = torch.nn.Linear(in_features,
                                      out_features,
                                      bias=True,
                                      device=None,
                                      dtype=None)

    def forward(self, x):
        return self.linear(x)

model = SimpleModel(4, 1)
type(model)
isinstance(model, torch.nn.Module)
SimpleModel.__mro__

print(list(model.__dict__.keys()))
print(list(model._modules.keys()))
print(list(model._parameters.keys()))
print(list(model._buffers.keys()))

print(list(model.linear._modules.keys()))
print(list(model.linear._parameters.keys()))
print(list(model.linear._buffers.keys()))

print("input_size" in model.__dict__)
print("output_size" in model.__dict__)
print("linear" in model.__dict__)

print("linear" in model._modules)

print(model.linear is model._modules["linear"])

print(list(model.named_children()))

# Forward execution
x = torch.randn(3, 4)
y = model(x)

print(f"Input shape: {x.shape}")
print(f"Output shape: {y.shape}")
print(f"Weight shape: {model.linear.weight.shape}")
print(f"Bias shape: {model.linear.bias.shape}")

assert x.shape == (3, 4)
assert y.shape == (3, 1)
assert model.linear.weight.shape == (1, 4)
assert model.linear.bias.shape == (1,)

class BrokenModel(torch.nn.Module):
    def __init__(self):
        self.linear = torch.nn.Linear(4, 1)
        super().__init__()

try:
    broken_model = BrokenModel()
except AttributeError as error:
    print(type(error).__name__)
    print(error)
