"""SM75-compatible query-tiled online-softmax attention for MiniMax-H3 DiT and ViT3D VAE."""

from __future__ import annotations

import torch
import triton
import triton.language as tl


@triton.jit
def _query_tiled_attention(Q, K, V, O,
                           T: tl.constexpr, H: tl.constexpr, D: tl.constexpr,
                           BQ: tl.constexpr, BK: tl.constexpr, BD: tl.constexpr):
    q_block = tl.program_id(0)
    head = tl.program_id(1)
    qs = q_block * BQ + tl.arange(0, BQ)
    ks = tl.arange(0, BK)
    ds = tl.arange(0, BD)
    q_ptr = (qs[:, None] * H + head) * D + ds[None, :]
    q = tl.load(Q + q_ptr, (qs[:, None] < T) & (ds[None, :] < D), 0)
    m_i = tl.full((BQ,), -float("inf"), tl.float32)
    l_i = tl.full((BQ,), 0.0, tl.float32)
    acc = tl.zeros((BQ, BD), tl.float32)
    scale = 1.0 / tl.sqrt(tl.full((), D, tl.float32))
    for block in range(tl.cdiv(T, BK)):
        key_rows = block * BK + ks
        kv_ptr = (key_rows[:, None] * H + head) * D + ds[None, :]
        kv_mask = (key_rows[:, None] < T) & (ds[None, :] < D)
        k = tl.load(K + kv_ptr, kv_mask, 0)
        v = tl.load(V + kv_ptr, kv_mask, 0)
        scores = tl.sum(q[:, None, :] * k[None, :, :], axis=2) * scale
        scores = tl.where((qs[:, None] < T) & (key_rows[None, :] < T),
                          scores, -float("inf"))
        block_max = tl.max(scores, axis=1)
        m_new = tl.maximum(m_i, block_max)
        alpha = tl.exp(m_i - m_new)
        probs = tl.exp(scores - m_new[:, None])
        probs = tl.where(key_rows[None, :] < T, probs, 0.0)
        l_i = l_i * alpha + tl.sum(probs, axis=1)
        acc = acc * alpha[:, None] + tl.sum(probs[:, :, None] * v[None, :, :], axis=1)
        m_i = m_new
    out = acc / l_i[:, None]
    o_ptr = (qs[:, None] * H + head) * D + ds[None, :]
    tl.store(O + o_ptr, out, (qs[:, None] < T) & (ds[None, :] < D))


def triton_attention(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor,
                     block_q: int = 4, block_k: int = 16) -> torch.Tensor:
    """Noncausal attention for [tokens, heads, 64 or 128], with FP32 online reductions."""
    if q.ndim != 3 or q.shape != k.shape or q.shape != v.shape:
        raise ValueError("q, k and v must share [tokens, heads, head_dim] shape")
    tokens, heads, head_dim = q.shape
    if tokens <= 0 or head_dim not in (64, 128):
        raise ValueError("H3 attention requires positive tokens and head_dim 64 or 128")
    if not (q.is_cuda and k.is_cuda and v.is_cuda):
        raise ValueError("Triton attention requires CUDA tensors")
    if q.device != k.device or q.device != v.device:
        raise ValueError("q, k and v must be on the same CUDA device")
    output_dtype = q.dtype
    # SM75 has no native BF16 PTX. Keep every Triton pointer FP32 so the
    # compiler cannot emit SM80-only BF16 loads, stores, or conversions.
    q, k, v = (x.to(torch.float32).contiguous() for x in (q, k, v))
    out = torch.empty(q.shape, device=q.device, dtype=torch.float32)
    grid = (triton.cdiv(tokens, block_q), heads)
    _query_tiled_attention[grid](
        q, k, v, out, tokens, heads, head_dim,
        block_q, block_k, triton.next_power_of_2(head_dim),
        num_warps=4, num_stages=1,
    )
    return out.to(output_dtype)
