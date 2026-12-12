#!/usr/bin/env python3
"""Stage 10: bounded Triton Q6_K block decode parity on a real GGUF tensor."""
from __future__ import annotations
import json, time
from pathlib import Path
import numpy as np
import torch
import triton
import triton.language as tl
from gguf import GGUFReader
from gguf.quants import dequantize

GGUF_PATH = Path(r"C:\Users\User\PycharmProjects\pythonProject\models\diffusion_models\minimax_h3_fl2va_hyperflow_flash_14b-Q4_K_M.gguf")
TARGET = "blocks.0.attn.out_proj.weight"
BLOCKS = 32

@triton.jit
def _q6k_decode(RAW, OUT, X: tl.constexpr):
    bid = tl.program_id(0)
    x = tl.arange(0, X)
    half = x // 128
    local = x % 128
    lane = local % 32
    group = local // 32
    ql_offset = half * 64 + lane + (group % 2) * 32
    ql_byte = tl.load(RAW + bid * 210 + ql_offset).to(tl.int32)
    low_nibble = tl.where(group < 2, ql_byte & 15, ql_byte >> 4)
    qh_byte = tl.load(RAW + bid * 210 + 128 + half * 32 + lane).to(tl.int32)
    qh_bits = (qh_byte >> (group * 2)) & 3
    quant = (low_nibble | (qh_bits << 4)) - 32
    scale_index = half * 8 + lane // 16 + group * 2
    scale_byte = tl.load(RAW + bid * 210 + 192 + scale_index).to(tl.int32)
    scale = tl.where(scale_byte >= 128, scale_byte - 256, scale_byte)
    d_bits = tl.load(RAW + bid * 210 + 208).to(tl.uint16) | (tl.load(RAW + bid * 210 + 209).to(tl.uint16) << 8)
    d = tl.cast(d_bits, tl.float16, bitcast=True).to(tl.float32)
    value = d * scale.to(tl.float32) * quant.to(tl.float32)
    tl.store(OUT + bid * 256 + x, value)

def emit(v):
    print(json.dumps(v, separators=(",", ":"), ensure_ascii=False))

def main():
    if not torch.cuda.is_available():
        emit({"status":"unavailable","reason":"cuda_unavailable"}); return 2
    try:
        reader = GGUFReader(str(GGUF_PATH), mode="r")
        tensor = next(t for t in reader.tensors if str(t.name) == TARGET)
        raw_all = np.asarray(tensor.data, dtype=np.uint8)
        raw_blocks = np.ascontiguousarray(raw_all.reshape(-1, 210)[:BLOCKS])
        expected = dequantize(raw_blocks, tensor.tensor_type).reshape(-1)
        raw_gpu = torch.from_numpy(raw_blocks.reshape(-1).copy()).to("cuda")
        out = torch.empty((BLOCKS * 256,), device="cuda", dtype=torch.float32)
        torch.cuda.reset_peak_memory_stats()
        start = time.perf_counter()
        _q6k_decode[(BLOCKS,)](raw_gpu, out, 256, num_warps=4)
        torch.cuda.synchronize()
        elapsed = time.perf_counter() - start
        ref = torch.from_numpy(expected).to("cuda")
        error = float((out - ref).abs().max().item())
        rmse = float(torch.mean((out - ref) ** 2).sqrt().item())
        ok = error <= 1e-6 and torch.isfinite(out).all().item()
        emit({"status":"ok" if ok else "mismatch","device":torch.cuda.get_device_name(0),
              "compute_capability":list(torch.cuda.get_device_capability(0)),
              "format":"Q6_K","blocks":BLOCKS,"elements":int(out.numel()),
              "max_abs_error":error,"rmse":rmse,"kernel_seconds":round(elapsed,6),
              "peak_allocated_mb":round(torch.cuda.max_memory_allocated()/1048576,2)})
        return 0 if ok else 3
    except Exception as exc:
        emit({"status":"error","stage":"q6k_triton_decode","error":type(exc).__name__,"message":str(exc)[:160]})
        return 4

if __name__ == "__main__":
    raise SystemExit(main())
