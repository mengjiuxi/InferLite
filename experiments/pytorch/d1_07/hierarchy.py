import torch
from torch import nn
class RepeatedBlock(torch.nn.Module):
    def __init__(self, registered=False):
        super(RepeatedBlock, self).__init__()
        self.registered = registered
        linear = nn.Linear(4, 4)
        if self.registered:
            self.layers = nn.ModuleList([linear, linear])
        else:
            self.layers = [linear, linear]

    def forward(self, x):
        for layer in self.layers:
            x = layer(x)
        return x

plain_model = RepeatedBlock(registered=False)
registered_model = RepeatedBlock(registered=True)

x = torch.randn(2, 4)
cpu_result_plain = plain_model(x)
cpu_result_registered = registered_model(x)

print(list(plain_model.parameters()))
print(list(registered_model.parameters()))

for name, param in plain_model.named_parameters():
    print(f"{name}: {param.shape}")

for name, param in registered_model.named_parameters(remove_duplicate=False):
    print(f"{name}: {param.shape}")

assert registered_model.layers[0] is registered_model.layers[1]


plain_param_count = sum(p.numel() for p in plain_model.parameters())
registered_param_count = sum(p.numel() for p in registered_model.parameters())

print(f"Plain model parameter count: {plain_param_count}")
print(f"Registered model parameter count: {registered_param_count}")

sequential = nn.Sequential(*registered_model.layers)
torch.testing.assert_close(sequential(x), registered_model(x))