#!/usr/bin/env python3
"""Stage 69: query-tiled online-softmax attention using explicit reductions at 2048 tokens."""
from __future__ import annotations
import json
import torch
import torch.nn.functional as F
import triton
import triton.language as tl

TOKENS = 16384
HEADS = 56
HEAD_DIM = 128
BLOCK_Q = 8
BLOCK_K = 16
REPEATS = 3

@triton.jit
def query_tiled_attention(Q, K, V, O,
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

def main():
    try:
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA unavailable")
        torch.manual_seed(6601)
        q = torch.randn((1, HEADS, TOKENS, HEAD_DIM), device="cuda", dtype=torch.float32)
        k = torch.randn_like(q)
        v = torch.randn_like(q)
        qh, kh, vh = (x.permute(0, 2, 1, 3).contiguous() for x in (q, k, v))
        out = torch.empty_like(qh)
        ref = F.scaled_dot_product_attention(q, k, v, is_causal=False).permute(0, 2, 1, 3)
        grid = (triton.cdiv(TOKENS, BLOCK_Q), HEADS)
        bd = triton.next_power_of_2(HEAD_DIM)
        query_tiled_attention[grid](qh, kh, vh, out, TOKENS, HEADS, HEAD_DIM,
                                    BLOCK_Q, BLOCK_K, bd, num_warps=4, num_stages=1)
        torch.cuda.synchronize()
        torch.testing.assert_close(out, ref, atol=2e-4, rtol=2e-4)
        timings = []
        for _ in range(REPEATS):
            a = torch.cuda.Event(enable_timing=True)
            b = torch.cuda.Event(enable_timing=True)
            a.record()
            query_tiled_attention[grid](qh, kh, vh, out, TOKENS, HEADS, HEAD_DIM,
                                        BLOCK_Q, BLOCK_K, bd, num_warps=4, num_stages=1)
            b.record()
            b.synchronize()
            timings.append(a.elapsed_time(b) / 1000.0)
        diff = (out - ref).abs()
        timings.sort()
        print(json.dumps({
            "status": "ok", "device": torch.cuda.get_device_name(0),
            "compute_capability": list(torch.cuda.get_device_capability(0)),
            "tokens": TOKENS, "heads": HEADS, "head_dim": HEAD_DIM,
            "attention": "query_tiled_online_softmax_reduction_fp32",
            "block_q": BLOCK_Q, "block_k": BLOCK_K,
            "max_abs_error": float(diff.max().item()),
            "rmse": float(diff.square().mean().sqrt().item()),
            "median_kernel_seconds": timings[len(timings)//2]
        }, separators=(",", ":")))
        return 0
    except Exception as exc:
        print(json.dumps({"status": "error", "error": type(exc).__name__,
                          "message": str(exc)[-220:].replace(chr(10), " ")},
                         separators=(",", ":")))
        return 1

if __name__ == "__main__":
    raise SystemExit(main())
