#!/usr/bin/env python3
"""Stage 58: validate full non-causal H3 self-attention against PyTorch SDPA."""
from __future__ import annotations
import json
import torch
import torch.nn.functional as F
import triton
import triton.language as tl

TOKENS = 256
HEADS = 56
HEAD_DIM = 128
REPEATS = 5

@triton.jit
def attention(Q, K, V, O, T: tl.constexpr, H: tl.constexpr, D: tl.constexpr, BK: tl.constexpr, BD: tl.constexpr):
    qrow = tl.program_id(0)
    head = tl.program_id(1)
    ks = tl.arange(0, BK)
    ds = tl.arange(0, BD)
    q = tl.load(Q + (qrow * H + head) * D + ds, ds < D, 0).to(tl.float32)
    base = head * D
    kp = K + base + ks[:, None] * (H * D) + ds[None, :]
    vp = V + base + ks[:, None] * (H * D) + ds[None, :]
    mask = (ks[:, None] < T) & (ds[None, :] < D)
    k = tl.load(kp, mask, 0).to(tl.float32)
    v = tl.load(vp, mask, 0).to(tl.float32)
    scores = tl.sum(k * q[None, :], axis=1) * (1.0 / tl.sqrt(tl.full((), D, tl.float32)))
    scores = tl.where(ks < T, scores, -float('inf'))
    probs = tl.exp(scores - tl.max(scores, axis=0))
    probs = probs / tl.sum(probs, axis=0)
    out = tl.sum(v * probs[:, None], axis=0)
    tl.store(O + (qrow * H + head) * D + ds, out, ds < D)

def main():
    try:
        if not torch.cuda.is_available():
            raise RuntimeError('CUDA unavailable')
        torch.manual_seed(5801)
        q = torch.randn((1, HEADS, TOKENS, HEAD_DIM), device='cuda', dtype=torch.float32)
        k = torch.randn_like(q)
        v = torch.randn_like(q)
        qh, kh, vh = (x.permute(0, 2, 1, 3).contiguous() for x in (q, k, v))
        out = torch.empty_like(qh)
        ref = F.scaled_dot_product_attention(q, k, v, is_causal=False).permute(0, 2, 1, 3)
        grid = (TOKENS, HEADS)
        bk, bd = triton.next_power_of_2(TOKENS), triton.next_power_of_2(HEAD_DIM)
        attention[grid](qh, kh, vh, out, TOKENS, HEADS, HEAD_DIM, bk, bd, num_warps=8)
        torch.cuda.synchronize()
        torch.testing.assert_close(out, ref, atol=2e-4, rtol=2e-4)
        timings = []
        for _ in range(REPEATS):
            a = torch.cuda.Event(enable_timing=True); b = torch.cuda.Event(enable_timing=True)
            a.record()
            attention[grid](qh, kh, vh, out, TOKENS, HEADS, HEAD_DIM, bk, bd, num_warps=8)
            b.record(); b.synchronize()
            timings.append(a.elapsed_time(b) / 1000.0)
        diff = (out - ref).abs()
        timings.sort()
        print(json.dumps({'status':'ok','device':torch.cuda.get_device_name(0),
            'compute_capability':list(torch.cuda.get_device_capability(0)),
            'tokens':TOKENS,'heads':HEADS,'head_dim':HEAD_DIM,
            'attention':'full_non_causal','max_abs_error':float(diff.max().item()),
            'rmse':float(diff.square().mean().sqrt().item()),
            'median_kernel_seconds':timings[len(timings)//2]}, separators=(',',':')))
        return 0
    except Exception as exc:
        print(json.dumps({'status':'error','error':type(exc).__name__,
            'message':str(exc)[-220:].replace(chr(10),' ')}, separators=(',',':')))
        return 1

if __name__ == '__main__':
    raise SystemExit(main())
