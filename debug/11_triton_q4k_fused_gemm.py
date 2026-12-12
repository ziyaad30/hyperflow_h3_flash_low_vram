#!/usr/bin/env python3
"""Stage 11: fused Q4_K decode + GEMM parity on a bounded real GGUF slice."""
from __future__ import annotations
import json, time
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F
import triton
import triton.language as tl
from gguf import GGUFReader
from gguf.quants import dequantize

GGUF_PATH = Path(r"C:\Users\User\PycharmProjects\pythonProject\models\diffusion_models\minimax_h3_fl2va_hyperflow_flash_14b-Q4_K_M.gguf")
TARGET = "blocks.10.attn.k_proj.down.weight"
TOKEN_ROWS = 4
OUT_ROWS = 16

@triton.jit
def _q4k_fused_gemm(RAW, X, Y, NB: tl.constexpr, K: tl.constexpr, N: tl.constexpr, M: tl.constexpr):
    mi = tl.program_id(0) * 4 + tl.arange(0, 4)
    ni = tl.program_id(1) * 16 + tl.arange(0, 16)
    kk = tl.arange(0, 256)
    group = kk // 64
    within = kk % 64
    j = group * 2 + (within >= 32).to(tl.int32)
    acc = tl.zeros((4, 16), tl.float32)
    for bi in range(NB):
        base = ni[:, None] * (NB * 144) + bi * 144
        d_bits = tl.load(RAW + base + 0).to(tl.uint16) | (tl.load(RAW + base + 1).to(tl.uint16) << 8)
        dm_bits = tl.load(RAW + base + 2).to(tl.uint16) | (tl.load(RAW + base + 3).to(tl.uint16) << 8)
        d = tl.cast(d_bits, tl.float16, bitcast=True).to(tl.float32)
        dm = tl.cast(dm_bits, tl.float16, bitcast=True).to(tl.float32)
        sj = tl.load(RAW + base + 4 + j[None, :])
        sj4 = tl.load(RAW + base + 4 + j[None, :] + 4)
        sjm4 = tl.load(RAW + base + 4 + j[None, :] - 4, j[None, :] >= 4, 0)
        ds = tl.where(j[None, :] < 4, sj & 63, (sj4 & 15) | ((sjm4 >> 6) << 4))
        ms = tl.where(j[None, :] < 4, sj4 & 63, (sj4 >> 4) | ((sj[None, :] >> 6) << 4))
        qb = tl.load(RAW + base + 16 + group[None, :] * 32 + (within[None, :] % 32))
        q = tl.where(within[None, :] < 32, qb & 15, qb >> 4)
        w = d * ds.to(tl.float32) * q.to(tl.float32) - dm * ms.to(tl.float32)
        xv = tl.load(X + mi[:, None] * K + bi * 256 + kk[None, :], mi[:, None] < M, 0)
        acc += tl.sum(xv[:, None, :] * w[None, :, :], axis=2)
    tl.store(Y + mi[:, None] * N + ni[None, :], acc, (mi[:, None] < M) & (ni[None, :] < N))

def emit(v):
    print(json.dumps(v, separators=(",", ":"), ensure_ascii=False))

def main():
    if not torch.cuda.is_available():
        emit({"status":"unavailable","reason":"cuda_unavailable"}); return 2
    try:
        reader = GGUFReader(str(GGUF_PATH), mode="r")
        tensor = next(t for t in reader.tensors if str(t.name) == TARGET)
        raw_all = np.asarray(tensor.data, dtype=np.uint8)
        logical_out, k_size = 256, 5376
        nb = k_size // 256
        raw = np.ascontiguousarray(raw_all.reshape(logical_out, nb * 144)[:OUT_ROWS])
        ref_w = dequantize(raw, tensor.tensor_type).astype(np.float32, copy=False)
        torch.manual_seed(1234)
        x = torch.randn((TOKEN_ROWS, k_size), dtype=torch.float32)
        expected = F.linear(x, torch.from_numpy(ref_w))
        raw_gpu = torch.from_numpy(raw.reshape(-1).copy()).to("cuda")
        x_gpu = x.to("cuda")
        y_gpu = torch.empty((TOKEN_ROWS, OUT_ROWS), device="cuda", dtype=torch.float32)
        torch.cuda.reset_peak_memory_stats()
        start = time.perf_counter()
        _q4k_fused_gemm[(1, 1)](raw_gpu, x_gpu, y_gpu, nb, k_size, OUT_ROWS, TOKEN_ROWS, num_warps=4)
        torch.cuda.synchronize()
        elapsed = time.perf_counter() - start
        err = (y_gpu.cpu() - expected).abs()
        max_error = float(err.max().item())
        rmse = float(err.square().mean().sqrt().item())
        ok = max_error <= 2e-4 and torch.isfinite(y_gpu).all().item()
        emit({"status":"ok" if ok else "mismatch","device":torch.cuda.get_device_name(0),
              "compute_capability":list(torch.cuda.get_device_capability(0)),"format":"Q4_K",
              "shape":{"tokens":TOKEN_ROWS,"out_features":OUT_ROWS,"in_features":k_size},
              "max_abs_error":max_error,"rmse":rmse,"kernel_seconds":round(elapsed,6),
              "peak_allocated_mb":round(torch.cuda.max_memory_allocated()/1048576,2)})
        return 0 if ok else 3
    except Exception as exc:
        detail = str(exc)
        # Keep the actionable compiler diagnostic, not only the echoed source.
        emit({"status":"error","stage":"q4k_fused_gemm","error":type(exc).__name__,
              "message":detail[-320:].replace("\\n", " ")})
        return 4

if __name__ == "__main__":
    raise SystemExit(main())
