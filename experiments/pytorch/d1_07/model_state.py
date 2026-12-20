import torch
from torch import nn
import copy

from torch.testing import assert_close

class Mymodel(nn.Module):
    def __init__(self):
        super().__init__()
        self.layer = nn.Linear(4, 2)
        self.offset = nn.Buffer(torch.zeros(2), persistent=True)
        self.scale = nn.Buffer(torch.ones(2), persistent=False)
        self.scratch = torch.Tensor()

    def forward(self, x):
        return (self.layer(x) + self.offset) * self.scale

model = Mymodel()
state = model.state_dict()
snapshot = copy.deepcopy(state)

print(state.keys())
print(model.offset.data_ptr())
print(state['offset'].data_ptr())
print(snapshot['offset'].data_ptr())

torch.save(snapshot, "checkpoint.pt")

model.offset.add_(1)
print(state['offset'])
print(snapshot['offset'])

restored_model = Mymodel()
restored_model.load_state_dict(torch.load("checkpoint.pt"))
x = torch.randn(3, 4)
assert_close(restored_model(x), model(x))


# Device placement
original = restored_model
converted = restored_model.to("cuda")
assert original is converted

# print the model weight's device of both model
print("Device of restored model weights:", original.layer.weight.device)
print("Device of restored model offset:", original.offset.device)
print("Device of converted model offset:", converted.offset.device)
print("Device of restored model scale:", original.scale.device)
print("Device of converted model scale:", converted.scale.device)
print("Device of restored model scratch:", original.scratch.device)
print("Device of converted model scratch:", converted.scratch.device)