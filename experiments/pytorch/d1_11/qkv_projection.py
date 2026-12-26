import torch
from torch import nn

from scaled_dot_product_attention import print_stats


@torch.no_grad()
def main() -> None:
    torch.manual_seed(42)
    x = torch.randn(2, 8, 32, dtype=torch.float32, device="cuda")
    projection_dim = 16
    linear_options = dict(bias=False, device=x.device, dtype=x.dtype)

    q_proj = nn.Linear(x.shape[-1], projection_dim, **linear_options)
    k_proj = nn.Linear(x.shape[-1], projection_dim, **linear_options)
    v_proj = nn.Linear(x.shape[-1], projection_dim, **linear_options)
    q, k, v = q_proj(x), k_proj(x), v_proj(x)

    qkv_proj = nn.Linear(x.shape[-1], 3 * projection_dim, **linear_options)
    # Each row of a Linear weight produces one output feature.
    qkv_proj.weight.copy_(torch.cat((q_proj.weight, k_proj.weight, v_proj.weight), dim=0))
    qkv = qkv_proj(x)
    # These views keep the full 48-feature stride between tokens.
    q_chunk, k_chunk, v_chunk = qkv.chunk(3, dim=-1)

    torch.testing.assert_close(q_chunk, q)
    torch.testing.assert_close(k_chunk, k)
    torch.testing.assert_close(v_chunk, v)

    print("Separate projections")
    print_stats(q=q, k=k, v=v)
    print("Combined projection after chunk()")
    print_stats(q=q_chunk, k=k_chunk, v=v_chunk)


if __name__ == "__main__":
    main()
