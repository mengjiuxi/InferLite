import torch
from torch import nn

layer = nn.Linear(4, 4)
model = nn.Sequential(layer, layer)
x = torch.randn(2, 4)

events = []
names = {model: "model", layer: "layer"}


def record_pre_hook(module, inputs):
    events.append(f"{names[module]}.pre")


def record_forward_hook(module, inputs, output):
    events.append(f"{names[module]}.forward")


handles = [
    model.register_forward_pre_hook(record_pre_hook),
    model.register_forward_hook(record_forward_hook),
    layer.register_forward_pre_hook(record_pre_hook),
    layer.register_forward_hook(record_forward_hook),
]

# Both calls visit the same layer twice, so expect two pairs of layer events.
expected_layer_events = ["layer.pre", "layer.forward"] * 2

y1 = model(x)
print("Case A (model(x)):", events)
assert events == ["model.pre", *expected_layer_events, "model.forward"]

events.clear()
y2 = model.forward(x)
print("Case B (model.forward(x)):", events)
assert events == expected_layer_events
torch.testing.assert_close(y1, y2)

for handle in handles:
    handle.remove()
events.clear()
model(x)
print("Case C (hooks removed):", events)
assert events == []
