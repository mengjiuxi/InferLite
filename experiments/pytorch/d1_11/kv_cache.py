import torch

if __package__:
    from .causal_multi_head_attention import CausalMultiHeadAttention
else:  # Allow running this experiment directly.
    from causal_multi_head_attention import CausalMultiHeadAttention


@torch.no_grad()
def check_against_reference(device: str) -> None:
    batch, tokens, model_dim, num_heads = 2, 8, 64, 4
    model = CausalMultiHeadAttention(model_dim, num_heads).to(device=device, dtype=torch.float32)
    x = torch.randn(batch, tokens, model_dim, device=device, dtype=torch.float32)
    expected = model(x)

    prefix_len = 4
    prefix_output, cache = model.prefill(x[:, :prefix_len])
    outputs = [prefix_output]
    for pos in range(prefix_len, tokens):
        token = x[:, pos : pos + 1]
        output, cache = model.decode(token, cache)
        outputs.append(output)
        k, v = cache
        q_shape = (batch, num_heads, token.size(1), model.head_dim)
        print(f"{device} token {pos + 1}: Q={q_shape} K={tuple(k.shape)} V={tuple(v.shape)}")

    reconstructed = torch.cat(outputs, dim=1)
    torch.testing.assert_close(reconstructed, expected, rtol=1e-5, atol=1e-6)
    max_error = (reconstructed - expected).abs().max().item()
    print(f"{device} FP32 cached vs full max absolute error = {max_error:.3g}")


if __name__ == "__main__":
    torch.manual_seed(42)
    check_against_reference("cpu")
    if torch.cuda.is_available():
        check_against_reference("cuda")
    else:
        print("Skipping CUDA checks because CUDA is unavailable.")
