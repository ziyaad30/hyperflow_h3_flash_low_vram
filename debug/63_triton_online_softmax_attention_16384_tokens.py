#!/usr/bin/env python3
"""Stage 63: validate tiled online-softmax full non-causal attention."""
from __future__ import annotations
import json
import torch
import torch.nn.functional as F
import triton
import triton.language as tl

TOKENS = 16384
HEADS = 56
HEAD_DIM = 128
BLOCK_K = 64
REPEATS = 5

@triton.jit
def online_attention(Q, K, V, O, T: tl.constexpr, H: tl.constexpr,
                     D: tl.constexpr, BK: tl.constexpr, BD: tl.constexpr):
    qrow = tl.program_id(0)
    head = tl.program_id(1)
    ds = tl.arange(0, BD)
    ks = tl.arange(0, BK)
    q = tl.load(Q + (qrow * H + head) * D + ds, ds < D, 0).to(tl.float32)
    base = head * D
    m_i = tl.full((), -float("inf"), tl.float32)
    l_i = tl.full((), 0.0, tl.float32)
    acc = tl.zeros((BD,), tl.float32)
    scale = 1.0 / tl.sqrt(tl.full((), D, tl.float32))
    for block in range(tl.cdiv(T, BK)):
        key_rows = block * BK + ks
        ptr = base + key_rows[:, None] * (H * D) + ds[None, :]
        mask = (key_rows[:, None] < T) & (ds[None, :] < D)
        k = tl.load(K + ptr, mask, 0).to(tl.float32)
        v = tl.load(V + ptr, mask, 0).to(tl.float32)
        scores = tl.sum(k * q[None, :], axis=1) * scale
        scores = tl.where(key_rows < T, scores, -float("inf"))
        block_max = tl.max(scores, axis=0)
        m_new = tl.maximum(m_i, block_max)
        alpha = tl.exp(m_i - m_new)
        probs = tl.exp(scores - m_new)
        l_i = l_i * alpha + tl.sum(probs, axis=0)
        acc = acc * alpha + tl.sum(v * probs[:, None], axis=0)
        m_i = m_new
    out = acc / l_i
    tl.store(O + (qrow * H + head) * D + ds, out, ds < D)

def main():
    try:
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA unavailable")
        torch.manual_seed(6301)
        q = torch.randn((1, HEADS, TOKENS, HEAD_DIM), device="cuda", dtype=torch.float32)
        k = torch.randn_like(q)
        v = torch.randn_like(q)
        qh, kh, vh = (x.permute(0, 2, 1, 3).contiguous() for x in (q, k, v))
        out = torch.empty_like(qh)
        ref = F.scaled_dot_product_attention(q, k, v, is_causal=False).permute(0, 2, 1, 3)
        grid = (TOKENS, HEADS)
        bd = triton.next_power_of_2(HEAD_DIM)
        online_attention[grid](qh, kh, vh, out, TOKENS, HEADS, HEAD_DIM,
                               BLOCK_K, bd, num_warps=8)
        torch.cuda.synchronize()
        torch.testing.assert_close(out, ref, atol=2e-4, rtol=2e-4)
        timings = []
        for _ in range(REPEATS):
            a = torch.cuda.Event(enable_timing=True)
            b = torch.cuda.Event(enable_timing=True)
            a.record()
            online_attention[grid](qh, kh, vh, out, TOKENS, HEADS, HEAD_DIM,
                                   BLOCK_K, bd, num_warps=8)
            b.record()
            b.synchronize()
            timings.append(a.elapsed_time(b) / 1000.0)
        diff = (out - ref).abs()
        timings.sort()
        print(json.dumps({
            "status": "ok", "device": torch.cuda.get_device_name(0),
            "compute_capability": list(torch.cuda.get_device_capability(0)),
            "tokens": TOKENS, "heads": HEADS, "head_dim": HEAD_DIM,
            "attention": "full_non_causal_online_softmax",
            "block_k": BLOCK_K, "max_abs_error": float(diff.max().item()),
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
