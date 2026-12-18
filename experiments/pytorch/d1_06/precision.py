import torch

values = torch.tensor([
    1.0,
    1.001,
    1.005,
    2049.0,
    65504.0,
    100000.0,
    1e-8
], dtype=torch.float32, device="cuda")

converted = values.to(torch.float16)
recovered = converted.to(torch.float32)

# Compare the original and recovered values, along with their absolute errors.
print("Original Values:")
for i, val in enumerate(values):
    print(f"  {i}: {val}")

print("\nRecovered Values:")
for i, val in enumerate(recovered):
    print(f"  {i}: {val}")

print("\nAbsolute Errors:")
for i, (orig, recov) in enumerate(zip(values, recovered)):
    print(f"  {i}: {abs(orig - recov)}")

print(torch.finfo(torch.float16))
print(torch.finfo(torch.bfloat16))
print(torch.finfo(torch.float32))