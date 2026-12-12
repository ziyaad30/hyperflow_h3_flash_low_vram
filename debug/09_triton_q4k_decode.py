#!/usr/bin/env python3
"""Stage 9: bounded Triton Q4_K block decode parity on a real GGUF tensor."""
from __future__ import annotations
import json, time
from pathlib import Path
import numpy as np
import torch
import triton
import triton.language as tl
from gguf import GGUFReader

GGUF_PATH = Path(r"C:\Users\User\PycharmProjects\pythonProject\models\diffusion_models\minimax_h3_fl2va_hyperflow_flash_14b-Q4_K_M.gguf")
TARGET = "blocks.10.attn.k_proj.down.weight"
BLOCKS = 32

@triton.jit
def _q4k_decode(RAW, OUT, N_BLOCKS: tl.constexpr, X: tl.constexpr):
    bid = tl.program_id(0)
    x = tl.arange(0, X)
    group = x // 64
    within = x % 64
    j = group * 2 + (within >= 32).to(tl.int32)
    base = bid * 144
    d_bits = tl.load(RAW + base + 0).to(tl.uint16) | (tl.load(RAW + base + 1).to(tl.uint16) << 8)
    dm_bits = tl.load(RAW + base + 2).to(tl.uint16) | (tl.load(RAW + base + 3).to(tl.uint16) << 8)
    d = tl.cast(d_bits, tl.float16, bitcast=True).to(tl.float32)
    dm = tl.cast(dm_bits, tl.float16, bitcast=True).to(tl.float32)
    sj = tl.load(RAW + base + 4 + j).to(tl.int32)
    sj4 = tl.load(RAW + base + 4 + j + 4).to(tl.int32)
    sjm4 = tl.load(RAW + base + 4 + j - 4, j >= 4, 0).to(tl.int32)
    dscale = tl.where(j < 4, sj & 63, (sj4 & 15) | ((sjm4 >> 6) << 4))
    mscale = tl.where(j < 4, sj4 & 63, (sj4 >> 4) | ((sj >> 6) << 4))
    qb = tl.load(RAW + base + 16 + group * 32 + (within % 32)).to(tl.int32)
    q = tl.where(within < 32, qb & 15, qb >> 4)
    value = d * dscale.to(tl.float32) * q.to(tl.float32) - dm * mscale.to(tl.float32)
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
        # GGUF Q4_K packed rows are [rows, blocks_per_row * 144].
        raw_blocks = np.ascontiguousarray(raw_all.reshape(-1, 144)[:BLOCKS])
        from debug_06_custom_quant_decode import decode_q4
        expected = decode_q4(raw_blocks.reshape(1, -1), 1, BLOCKS * 256).reshape(-1)
        raw_gpu = torch.from_numpy(raw_blocks.reshape(-1).copy()).to("cuda")
        out = torch.empty((BLOCKS * 256,), device="cuda", dtype=torch.float32)
        start = time.perf_counter()
        _q4k_decode[(BLOCKS,)](raw_gpu, out, BLOCKS, 256, num_warps=4)
        torch.cuda.synchronize()
        elapsed = time.perf_counter() - start
        ref = torch.from_numpy(expected).to("cuda")
        error = float((out - ref).abs().max().item())
        rmse = float(torch.mean((out - ref) ** 2).sqrt().item())
        ok = error <= 1e-6 and torch.isfinite(out).all().item()
        emit({"status":"ok" if ok else "mismatch","device":torch.cuda.get_device_name(0),
              "compute_capability":list(torch.cuda.get_device_capability(0)),
              "format":"Q4_K","blocks":BLOCKS,"elements":int(out.numel()),
              "max_abs_error":error,"rmse":rmse,"kernel_seconds":round(elapsed,6),
              "peak_allocated_mb":round(torch.cuda.max_memory_allocated()/1048576,2)})
        return 0 if ok else 3
    except Exception as exc:
        emit({"status":"error","stage":"q4k_triton_decode","error":type(exc).__name__,"message":str(exc)[:160]})
        return 4

if __name__ == "__main__":
    raise SystemExit(main())
