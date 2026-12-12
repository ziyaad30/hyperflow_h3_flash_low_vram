#!/usr/bin/env python3
"""Stage 8: minimal Triton compile/launch probe for the user's SM75 GPU."""
from __future__ import annotations
import json
import torch
import triton
import triton.language as tl

@triton.jit
def _probe_kernel(X, Y, N: tl.constexpr, BLOCK: tl.constexpr):
    i = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    x = tl.load(X + i, i < N, 0)
    tl.store(Y + i, x * 1.25 + 0.5, i < N)

def emit(obj):
    print(json.dumps(obj, separators=(",", ":"), ensure_ascii=False))

def main():
    if not torch.cuda.is_available():
        emit({"status":"unavailable","reason":"cuda_unavailable"})
        return 2
    try:
        device = torch.device("cuda:0")
        props = torch.cuda.get_device_properties(device)
        x = torch.arange(4096, device=device, dtype=torch.float32)
        y = torch.empty_like(x)
        _probe_kernel[(triton.cdiv(x.numel(), 256),)](x, y, x.numel(), 256)
        torch.cuda.synchronize()
        expected = x * 1.25 + 0.5
        error = float((y - expected).abs().max().item())
        ok = error <= 1e-6
        emit({
            "status":"ok" if ok else "failed",
            "device":props.name,
            "compute_capability":list(props.major_minor) if hasattr(props,"major_minor") else [props.major,props.minor],
            "triton":triton.__version__,
            "elements":int(x.numel()),
            "max_abs_error":error
        })
        return 0 if ok else 3
    except Exception as exc:
        emit({"status":"error","stage":"triton_compile_or_launch","error":type(exc).__name__,"message":str(exc)[:180]})
        return 4

if __name__ == "__main__":
    raise SystemExit(main())
