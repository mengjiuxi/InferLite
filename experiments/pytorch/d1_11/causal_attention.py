import torch
import torch.nn.functional as F
from torch import nn

from scaled_dot_product_attention import scaled_dot_product_attention


@torch.no_grad()
def main() -> None:
    torch.manual_seed(42)
    batch, tokens, model_dim, heads = 2, 8, 64, 4
    x = torch.randn(batch, tokens, model_dim, device="cuda", dtype=torch.float32)
    projection = nn.Linear(model_dim, 3 * model_dim, bias=False, device=x.device, dtype=x.dtype)

    def project(sequence: torch.Tensor) -> tuple[torch.Tensor, ...]:
        qkv = projection(sequence)
        return tuple(
            part.view(batch, tokens, heads, model_dim // heads).transpose(1, 2)
            for part in qkv.chunk(3, dim=-1)
        )

    q, k, v = project(x)
    output = scaled_dot_product_attention(q, k, v, is_causal=True, debug=True)
    reference = F.scaled_dot_product_attention(q, k, v, dropout_p=0.0, is_causal=True)
    torch.testing.assert_close(output, reference, rtol=1e-5, atol=1e-6)
    print(f"CUDA FP32 manual vs reference max error = {(output - reference).abs().max().item():.3g}")

    prefix_len = 4
    changed_x = x.clone()
    changed_x[:, prefix_len:] = torch.randn_like(x[:, prefix_len:])
    changed_output = scaled_dot_product_attention(*project(changed_x), is_causal=True, debug=True)
    # Output layout is [batch, head, token, feature].
    torch.testing.assert_close(
        changed_output[:, :, :prefix_len], output[:, :, :prefix_len], rtol=1e-5, atol=1e-6
    )
    difference = (changed_output - output).abs()
    print(f"First four tokens max output change = {difference[:, :, :prefix_len].max().item():.3g}")
    print(f"Last four tokens max output change = {difference[:, :, prefix_len:].max().item():.3g}")
    print("Both passes verified zero future weights and row sums of one.")


if __name__ == "__main__":
    main()
