import torch
import torch.nn.functional as F
from torch import nn

from scaled_dot_product_attention import print_stats, scaled_dot_product_attention


def split_heads(tensor: torch.Tensor, num_heads: int, name: str) -> torch.Tensor:
    batch, tokens, model_dim = tensor.shape
    token_major = tensor.view(batch, tokens, num_heads, model_dim // num_heads)
    head_major = token_major.transpose(1, 2)
    print(f"{name} head split")
    print_stats(chunk=tensor, after_view=token_major, after_transpose=head_major)
    return head_major


@torch.no_grad()
def main() -> None:
    torch.manual_seed(42)
    batch, tokens, model_dim, num_heads = 2, 8, 64, 4
    x = torch.randn(batch, tokens, model_dim, dtype=torch.float32, device="cuda")
    qkv_proj = nn.Linear(model_dim, 3 * model_dim, bias=False, device=x.device, dtype=x.dtype)
    qkv = qkv_proj(x)
    print_stats(x=x, qkv=qkv)

    q_chunk, k_chunk, v_chunk = qkv.chunk(3, dim=-1)
    q = split_heads(q_chunk, num_heads, "Q")
    k = split_heads(k_chunk, num_heads, "K")
    v = split_heads(v_chunk, num_heads, "V")

    output = scaled_dot_product_attention(q, k, v, debug=True)
    reference = F.scaled_dot_product_attention(q, k, v, dropout_p=0.0, is_causal=False)
    torch.testing.assert_close(output, reference, rtol=1e-5, atol=1e-6)
    print(f"Manual vs reference max absolute error = {(output - reference).abs().max().item():.3g}")

    token_major = output.transpose(1, 2)
    # Place each token's heads next to each other before flattening them.
    packed = token_major.contiguous()
    merged = packed.view(batch, tokens, model_dim)
    print("Output head merge")
    print_stats(head_major=output, after_transpose=token_major, after_contiguous=packed, merged=merged)


if __name__ == "__main__":
    main()
