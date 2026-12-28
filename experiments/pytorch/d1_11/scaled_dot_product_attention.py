import torch
import math
import torch.nn.functional as F


def print_stats(**tensors: torch.Tensor) -> None:
    for name, tensor in tensors.items():
        print(
            f"{name}: shape={tuple(tensor.shape)}, stride={tensor.stride()}, "
            f"contiguous={tensor.is_contiguous()}"
        )


def scaled_dot_product_attention(
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        is_causal: bool = False,
        *,
        debug: bool = False,
) -> torch.Tensor:
    # @ treat the last two dims as data
    k_transposed = k.transpose(-2, -1)
    scores = (q @ k_transposed) / math.sqrt(k.shape[-1])
    future_mask = None
    if is_causal:
        future_mask = torch.triu(
            torch.ones(scores.shape[-2:], dtype=torch.bool, device=scores.device),
            diagonal=1,
        )
        scores = scores.masked_fill(future_mask, float("-inf"))
    weights = scores.softmax(dim=-1)
    output = weights @ v
    if debug:
        if future_mask is not None:
            assert (weights.masked_select(future_mask) == 0).all(), "Future tokens received attention"
        assert (weights >= 0).all(), "Attention weights must be non-negative"
        row_sums = weights.sum(dim=-1)
        torch.testing.assert_close(row_sums, torch.ones_like(row_sums), rtol=1e-5, atol=1e-6)
        batch_shape = torch.broadcast_shapes(q.shape[:-2], k.shape[:-2], v.shape[:-2])
        assert output.shape == (*batch_shape, q.shape[-2], v.shape[-1])
        print_stats(
            q=q, k=k, v=v, k_transposed=k_transposed,
            scores=scores, weights=weights, output=output,
        )
    return output


def check_against_reference(
    q: torch.Tensor, k: torch.Tensor, v: torch.Tensor
) -> torch.Tensor:
    output = scaled_dot_product_attention(q, k, v, debug=True)
    reference = F.scaled_dot_product_attention(
        q.unsqueeze(1),
        k.unsqueeze(1),
        v.unsqueeze(1),
        dropout_p=0.0,
        is_causal=False,
    ).squeeze(1)
    torch.testing.assert_close(output, reference, rtol=1e-5, atol=1e-6)
    max_error = (output - reference).abs().max().item()
    print(f"{q.device} manual vs reference: max absolute error = {max_error:.3g}")
    return output


if __name__ == "__main__":
    torch.manual_seed(42)
    q = torch.randn(2, 8, 16, dtype=torch.float32, device="cpu")
    k = torch.rand_like(q)
    v = torch.rand_like(q)
    cpu_output = check_against_reference(q, k, v)

    if torch.cuda.is_available():
        cuda_output = check_against_reference(q.cuda(), k.cuda(), v.cuda()).cpu()
        torch.testing.assert_close(cpu_output, cuda_output, rtol=1e-5, atol=1e-6)
        max_error = (cpu_output - cuda_output).abs().max().item()
        print(f"Manual CPU vs CUDA: max absolute error = {max_error:.3g}")
    else:
        print("Skipping CUDA checks because CUDA is unavailable.")
