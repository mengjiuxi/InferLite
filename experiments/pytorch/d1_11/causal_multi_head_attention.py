import torch
from torch import nn

if __package__:
    from .scaled_dot_product_attention import scaled_dot_product_attention
else:  # Allow running this experiment directly.
    from scaled_dot_product_attention import scaled_dot_product_attention


class CausalMultiHeadAttention(nn.Module):
    def __init__(self, model_dim: int, num_heads: int) -> None:
        super().__init__()
        if model_dim <= 0 or num_heads <= 0 or model_dim % num_heads != 0:
            raise ValueError("model_dim and num_heads must be positive and model_dim divisible by num_heads")
        self.num_heads = num_heads
        self.head_dim = model_dim // num_heads
        self.qkv_proj = nn.Linear(model_dim, 3 * model_dim, bias=False)
        self.out_proj = nn.Linear(model_dim, model_dim, bias=False)

    def _project_qkv(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        batch, tokens, _ = x.shape
        qkv = self.qkv_proj(x).view(batch, tokens, 3, self.num_heads, self.head_dim)
        # Each projection has shape [batch, head, token, feature].
        return qkv.transpose(1, 3).unbind(dim=2)

    def _project_output(self, context: torch.Tensor) -> torch.Tensor:
        merged = context.transpose(1, 2).flatten(start_dim=2)
        return self.out_proj(merged)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        output, _ = self.prefill(x)
        return output

    def prefill(
        self, x: torch.Tensor
    ) -> tuple[torch.Tensor, tuple[torch.Tensor, torch.Tensor]]:
        """Attend causally over a prefix and return its projected keys and values."""
        q, k, v = self._project_qkv(x)
        context = scaled_dot_product_attention(q, k, v, is_causal=True)
        return self._project_output(context), (k, v)

    def decode(
        self,
        x: torch.Tensor,
        cache: tuple[torch.Tensor, torch.Tensor],
    ) -> tuple[torch.Tensor, tuple[torch.Tensor, torch.Tensor]]:
        """Attend from one new token to the cached prefix and itself."""
        if x.ndim != 3 or x.size(1) != 1:
            raise ValueError("decode expects a single token with shape [batch, 1, model_dim]")
        cached_k, cached_v = cache
        if cached_k.shape != cached_v.shape:
            raise ValueError("cached keys and values must have the same shape")
        q, k, v = self._project_qkv(x)
        k = torch.cat((cached_k, k), dim=2)
        v = torch.cat((cached_v, v), dim=2)
        # All keys precede or coincide with this single query.
        context = scaled_dot_product_attention(q, k, v, is_causal=False)
        return self._project_output(context), (k, v)


@torch.no_grad()
def check_against_reference(device: str) -> None:
    model_dim, num_heads = 64, 4
    model = CausalMultiHeadAttention(model_dim, num_heads).to(device=device, dtype=torch.float32)
    reference = nn.MultiheadAttention(
        model_dim, num_heads, dropout=0.0, bias=False, batch_first=True,
        device=device, dtype=torch.float32,
    )
    reference.in_proj_weight.copy_(model.qkv_proj.weight)
    reference.out_proj.weight.copy_(model.out_proj.weight)

    for batch, tokens in ((2, 8), (1, 1), (3, 7)):
        x = torch.randn(batch, tokens, model_dim, device=device, dtype=torch.float32)
        future_mask = torch.ones(tokens, tokens, device=device, dtype=torch.bool).triu(diagonal=1)
        output = model(x)
        expected, _ = reference(x, x, x, attn_mask=future_mask, need_weights=False)
        max_error = (output - expected).abs().max().item()
        print(f"{device} FP32 {tuple(x.shape)} max absolute error = {max_error:.3g}")
        torch.testing.assert_close(output, expected, rtol=1e-5, atol=1e-6)


if __name__ == "__main__":
    torch.manual_seed(42)
    check_against_reference("cpu")
    if torch.cuda.is_available():
        check_against_reference("cuda")
    else:
        print("Skipping CUDA checks because CUDA is unavailable.")
