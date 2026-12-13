#!/usr/bin/env python3
"""Stage 56: validate MiniMax-H3 3-axis partial RoPE with a Triton kernel."""
from __future__ import annotations
import json
import torch
import triton
import triton.language as tl

HEADS = 56
HEAD_DIM = 128
ROPE_FREQ_DIM = 16
ROTARY_DIM = 6 * ROPE_FREQ_DIM
THETA = 10000.0
TOKENS = 4096
REPEATS = 5

@triton.jit
def rope_kernel(X, Y, COS, SIN, TOKENS: tl.constexpr,
                HEADS: tl.constexpr, HEAD_DIM: tl.constexpr,
                ROTARY_DIM: tl.constexpr, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    d = tl.arange(0, BLOCK)
    token = row // HEADS
    x = tl.load(X + row * HEAD_DIM + d, d < HEAD_DIM, other=0)
    c = tl.load(COS + token * ROTARY_DIM + d, d < ROTARY_DIM, other=1.0)
    s = tl.load(SIN + token * ROTARY_DIM + d, d < ROTARY_DIM, other=0.0)
    partner_d = tl.where(d < ROTARY_DIM // 2, d + ROTARY_DIM // 2, d - ROTARY_DIM // 2)
    partner = tl.load(X + row * HEAD_DIM + partner_d,
                      (d < ROTARY_DIM) & (d < HEAD_DIM), other=0)
    rotated = tl.where(d < ROTARY_DIM // 2, -partner, partner)
    y = tl.where(d < ROTARY_DIM, x * c + rotated * s, x)
    tl.store(Y + row * HEAD_DIM + d, y, d < HEAD_DIM)

def reference(x, cos, sin):
    rotary, passthrough = x[..., :ROTARY_DIM], x[..., ROTARY_DIM:]
    a, b = rotary.chunk(2, dim=-1)
    rotated = torch.cat((-b, a), dim=-1)
    return torch.cat((rotary * cos[:, None, :] + rotated * sin[:, None, :],
                      passthrough), dim=-1)

def main():
    try:
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA unavailable")
        device = "cuda"
        torch.manual_seed(5601)
        inv = 1.0 / (THETA ** (torch.arange(0, 2 * ROPE_FREQ_DIM, 2,
                                             device=device, dtype=torch.float32) /
                               (2 * ROPE_FREQ_DIM)))
        pos = torch.stack((
            torch.arange(TOKENS, device=device, dtype=torch.float32) % 97,
            (torch.arange(TOKENS, device=device, dtype=torch.float32) // 97) % 31,
            (torch.arange(TOKENS, device=device, dtype=torch.float32) // 3007) % 19,
        ), dim=1)
        freq = pos.unsqueeze(-1) * inv.view(1, 1, -1)
        freq = torch.cat((freq[:, 0], freq[:, 1], freq[:, 2]), dim=-1)
        freq = torch.cat((freq, freq), dim=-1)
        cos, sin = freq.cos().contiguous(), freq.sin().contiguous()
        x = torch.randn((TOKENS, HEADS, HEAD_DIM), device=device, dtype=torch.float32)
        ref = reference(x, cos, sin)
        out = torch.empty_like(x)
        grid = (TOKENS * HEADS,)
        rope_kernel[grid](x, out, cos, sin, TOKENS, HEADS, HEAD_DIM,
                          ROTARY_DIM, triton.next_power_of_2(HEAD_DIM))
        torch.cuda.synchronize()
        max_error = float((out - ref).abs().max().item())
        rmse = float(torch.mean((out - ref) ** 2).sqrt().item())
        torch.testing.assert_close(out, ref, atol=2e-6, rtol=2e-6)
        # Verify untouched tail explicitly.
        tail_error = float((out[..., ROTARY_DIM:] - x[..., ROTARY_DIM:]).abs().max().item())
        samples = []
        for _ in range(REPEATS):
            start = torch.cuda.Event(enable_timing=True)
            end = torch.cuda.Event(enable_timing=True)
            start.record()
            rope_kernel[grid](x, out, cos, sin, TOKENS, HEADS, HEAD_DIM,
                              ROTARY_DIM, triton.next_power_of_2(HEAD_DIM))
            end.record()
            end.synchronize()
            samples.append(start.elapsed_time(end) / 1000.0)
        samples.sort()
        print(json.dumps({"status":"ok","device":torch.cuda.get_device_name(0),
            "compute_capability":list(torch.cuda.get_device_capability(0)),
            "tokens":TOKENS,"heads":HEADS,"head_dim":HEAD_DIM,
            "rotary_dim":ROTARY_DIM,"pass_through_dim":HEAD_DIM-ROTARY_DIM,
            "axis_order":["t","h","w"],"rotation":"split_half",
            "max_abs_error":max_error,"rmse":rmse,
            "pass_through_max_error":tail_error,
            "median_kernel_seconds":samples[len(samples)//2]},
            separators=(",",":")))
        return 0
    except Exception as exc:
        print(json.dumps({"status":"error","error":type(exc).__name__,
            "message":str(exc)[-220:].replace("\n"," ")},separators=(",",":")))
        return 1

if __name__ == "__main__":
    raise SystemExit(main())
