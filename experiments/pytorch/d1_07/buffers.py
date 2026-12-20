import torch

class StatefulTransform(torch.nn.Module):
    def __init__(self, in_features, out_features):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.register_parameter("weight", torch.nn.Parameter(torch.randn(out_features), requires_grad=True))
        self.register_parameter("bias", torch.nn.Parameter(torch.randn(out_features), requires_grad=False))
        self.register_buffer("offset", torch.zeros(out_features), persistent=True)
        self.register_buffer("scale", torch.ones(out_features), persistent=False)
        self.plain = torch.tensor(torch.randn(out_features), requires_grad=False)
        self.plain_grad = torch.tensor(0.0, requires_grad=True)


    def forward(self, x):
        return (torch.mul(x, self.weight) + self.bias - self.offset) * self.scale

model = StatefulTransform(3, 4)
x = torch.randn(3, 4)
y = model(x)

print(list(model._parameters.keys()))
print(list(model._buffers.keys()))
print(list(model.state_dict().keys()))

for name, param in model.named_parameters():
    print(f"Parameter name: {name}, shape: {param.shape}, Dtype: {param.dtype}, device: {param.device}, requires_grad: {param.requires_grad}")

for name, buffer in model.named_buffers():
    print(f"Buffer name: {name}, shape: {buffer.shape}, Dtype: {buffer.dtype}, device: {buffer.device}")

t = torch.randn(2, 3)
p = torch.nn.Parameter(t)
model.register_buffer("new_buffer", t)
print(p is t)
print(model.new_buffer is t)
print(t.untyped_storage().data_ptr() == model.new_buffer.untyped_storage().data_ptr())

cpu_result = model(x)
model.to("cuda")
gpu_result = model(x.to("cuda"))

for name, param in model.named_parameters():
    print(f"Parameter name: {name}, device: {param.device}")

torch.testing.assert_close(gpu_result.cpu(), cpu_result)

try:
    gpu_result + model.plain
except RuntimeError as e:
    print(f"Caught exception: {type(e).__name__}: {e}")

bn = torch.nn.BatchNorm1d(4)

for name, param in bn.named_parameters():
    print(f"Parameter name: {name}, shape: {param.shape}, Dtype: {param.dtype}, device: {param.device}, requires_grad: {param.requires_grad}")
for name, buffer in bn.named_buffers():
    print(f"Buffer name: {name}, shape: {buffer.shape}, Dtype: {buffer.dtype}, device: {buffer.device}")
