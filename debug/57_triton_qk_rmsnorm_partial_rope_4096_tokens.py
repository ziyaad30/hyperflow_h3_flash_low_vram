#!/usr/bin/env python3
"""Stage 57: validate per-head Q/K RMSNorm + partial 3-axis RoPE in Triton."""
from __future__ import annotations
import json
import torch
import triton
import triton.language as tl

TOKENS = 4096
HEADS = 56
HEAD_DIM = 128
ROPE_FREQ_DIM = 16
ROTARY_DIM = 96
EPS = 1e-5
REPEATS = 5

@triton.jit
def qk_norm_rope(X, W, COS, SIN, Y, TOKENS: tl.constexpr,
                 HEADS: tl.constexpr, D: tl.constexpr,
                 ROTARY: tl.constexpr, EPS: tl.constexpr,
                 BLOCK: tl.constexpr):
    row = tl.program_id(0)
    d = tl.arange(0, BLOCK)
    x = tl.load(X + row * D + d, d < D, other=0).to(tl.float32)
    w = tl.load(W + d, d < D, other=0).to(tl.float32)
    mean_sq = tl.sum(x * x, axis=0) / D
    normed = x * tl.rsqrt(mean_sq + EPS) * w
    token = row // HEADS
    c = tl.load(COS + token * ROTARY + d, d < ROTARY, other=1.0)
    s = tl.load(SIN + token * ROTARY + d, d < ROTARY, other=0.0)
    partner_d = tl.where(d < ROTARY_DIM // 2, d + ROTARY_DIM // 2, d - ROTARY_DIM // 2)
    partner = tl.load(X + row * D + partner_d,
                      (d < ROTARY) & (d < D), other=0).to(tl.float32)
    partner_w = tl.load(W + partner_d,
                        (d < ROTARY) & (d < D), other=0).to(tl.float32)
    partner_normed = partner * tl.rsqrt(mean_sq + EPS) * partner_w
    rotated = tl.where(d < ROTARY_DIM // 2, -partner_normed, partner_normed)
    out = tl.where(d < ROTARY, normed * c + rotated * s, normed)
    tl.store(Y + row * D + d, out, d < D)

def rope_inputs(device):
    inv = 1.0 / (10000.0 ** (torch.arange(0, 2 * ROPE_FREQ_DIM, 2,
             device=device, dtype=torch.float32) / (2 * ROPE_FREQ_DIM)))
    ids = torch.arange(TOKENS, device=device, dtype=torch.float32)
    pos = torch.stack((ids % 97, (ids // 97) % 31, (ids // 3007) % 19), dim=1)
    f = pos.unsqueeze(-1) * inv.view(1, 1, -1)
    f = torch.cat((f[:, 0], f[:, 1], f[:, 2]), dim=-1)
    f = torch.cat((f, f), dim=-1)
    return f.cos().contiguous(), f.sin().contiguous()

def reference(x, weight, cos, sin):
    norm = x * torch.rsqrt(x.square().mean(dim=-1, keepdim=True) + EPS) * weight
    a, b = norm[..., :ROTARY_DIM // 2], norm[..., ROTARY_DIM // 2:ROTARY_DIM]
    rot = torch.cat((-b, a), dim=-1)
    return torch.cat((norm[..., :ROTARY_DIM] * cos[:, None, :] +
                      rot * sin[:, None, :], norm[..., ROTARY_DIM:]), dim=-1)

def main():
    try:
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA unavailable")
        torch.manual_seed(5701)
        dev = "cuda"
        cos, sin = rope_inputs(dev)
        xq = torch.randn((TOKENS, HEADS, HEAD_DIM), device=dev, dtype=torch.float32)
        xk = torch.randn_like(xq)
        wq = torch.randn((HEAD_DIM,), device=dev, dtype=torch.float32)
        wk = torch.randn_like(wq)
        outputs, refs, times = [], [], []
        grid = (TOKENS * HEADS,)
        for x, w in ((xq, wq), (xk, wk)):
            out = torch.empty_like(x)
            ref = reference(x, w, cos, sin)
            qk_norm_rope[grid](x, w, cos, sin, out, TOKENS, HEADS,
                               HEAD_DIM, ROTARY_DIM, EPS, HEAD_DIM)
            torch.cuda.synchronize()
            torch.testing.assert_close(out, ref, atol=3e-6, rtol=3e-6)
            outputs.append(out)
            refs.append(ref)
        for _ in range(REPEATS):
            start = torch.cuda.Event(enable_timing=True)
            end = torch.cuda.Event(enable_timing=True)
            start.record()
            qk_norm_rope[grid](xq, wq, cos, sin, outputs[0], TOKENS, HEADS,
                               HEAD_DIM, ROTARY_DIM, EPS, HEAD_DIM)
            qk_norm_rope[grid](xk, wk, cos, sin, outputs[1], TOKENS, HEADS,
                               HEAD_DIM, ROTARY_DIM, EPS, HEAD_DIM)
            end.record()
            end.synchronize()
            times.append(start.elapsed_time(end) / 1000.0)
        errors = []
        for out, ref in zip(outputs, refs):
            diff = out - ref
            errors.append({"max_abs_error":float(diff.abs().max().item()),
                           "rmse":float(diff.square().mean().sqrt().item())})
        times.sort()
        print(json.dumps({"status":"ok","device":torch.cuda.get_device_name(0),
            "compute_capability":list(torch.cuda.get_device_capability(0)),
            "tokens":TOKENS,"heads":HEADS,"head_dim":HEAD_DIM,
            "rotary_dim":ROTARY_DIM,"pass_through_dim":HEAD_DIM-ROTARY_DIM,
            "operations":["q_rmsnorm_then_rope","k_rmsnorm_then_rope"],
            "epsilon":EPS,"results":errors,
            "median_qk_pair_seconds":times[len(times)//2]},
            separators=(",",":")))
        return 0
    except Exception as exc:
        print(json.dumps({"status":"error","error":type(exc).__name__,
            "message":str(exc)[-220:].replace("\n"," ")},separators=(",",":")))
        return 1

if __name__ == "__main__":
    raise SystemExit(main())
