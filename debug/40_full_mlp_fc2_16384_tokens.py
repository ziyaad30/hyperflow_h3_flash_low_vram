#!/usr/bin/env python3
"""Stage 40: complete MLP fc2 projection (14,336 × 5,376) at 16,384 tokens."""
from __future__ import annotations
import json, time, statistics
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F
import triton
import triton.language as tl
from gguf import GGUFReader
from gguf.quants import dequantize

GGUF_PATH = Path(r"C:\Users\User\PycharmProjects\pythonProject\models\diffusion_models\minimax_h3_fl2va_hyperflow_flash_14b-Q4_K_M.gguf")
TOKEN_ROWS = 16384
Q4_OUT_ROWS = 256
Q6_OUT_ROWS = 5376
REPEATS = 5

@triton.jit
def _q4k_gemm(RAW, X, Y, NB: tl.constexpr, K: tl.constexpr, N: tl.constexpr, M: tl.constexpr):
    mi = tl.program_id(0) * 4 + tl.arange(0, 4)
    ni = tl.program_id(1)
    kk = tl.arange(0, 256)
    group = kk // 64
    within = kk % 64
    j = group * 2 + (within >= 32).to(tl.int32)
    acc = tl.zeros((4,), tl.float32)
    for bi in range(NB):
        base = ni * (NB * 144) + bi * 144
        db = tl.load(RAW + base).to(tl.uint16) | (tl.load(RAW + base + 1).to(tl.uint16) << 8)
        dmb = tl.load(RAW + base + 2).to(tl.uint16) | (tl.load(RAW + base + 3).to(tl.uint16) << 8)
        d = tl.cast(db, tl.float16, bitcast=True).to(tl.float32)
        dm = tl.cast(dmb, tl.float16, bitcast=True).to(tl.float32)
        sj = tl.load(RAW + base + 4 + j)
        sj4 = tl.load(RAW + base + 4 + j + 4)
        sjm4 = tl.load(RAW + base + 4 + j - 4, j >= 4, 0)
        ds = tl.where(j < 4, sj & 63, (sj4 & 15) | ((sjm4 >> 6) << 4))
        ms = tl.where(j < 4, sj4 & 63, (sj4 >> 4) | ((sj >> 6) << 4))
        qb = tl.load(RAW + base + 16 + group * 32 + (within % 32))
        q = tl.where(within < 32, qb & 15, qb >> 4)
        w = d * ds.to(tl.float32) * q.to(tl.float32) - dm * ms.to(tl.float32)
        xv = tl.load(X + mi[:, None] * K + bi * 256 + kk[None, :], mi[:, None] < M, 0)
        acc += tl.sum(xv * w[None, :], axis=1)
    tl.store(Y + mi * N + ni, acc, mi < M)

@triton.jit
def _q6k_gemm(RAW, X, Y, NB: tl.constexpr, K: tl.constexpr, N: tl.constexpr, M: tl.constexpr):
    mi = tl.program_id(1) * 4 + tl.arange(0, 4)
    ni = tl.program_id(0)
    kk = tl.arange(0, 256)
    half = kk // 128
    local = kk % 128
    lane = local % 32
    group = local // 32
    ql_offset = half * 64 + lane + (group % 2) * 32
    acc = tl.zeros((4,), tl.float32)
    for bi in range(NB):
        base = ni * (NB * 210) + bi * 210
        qlb = tl.load(RAW + base + ql_offset).to(tl.int32)
        low = tl.where(group < 2, qlb & 15, qlb >> 4)
        qhb = tl.load(RAW + base + 128 + half * 32 + lane).to(tl.int32)
        high = (qhb >> (group * 2)) & 3
        quant = (low | (high << 4)) - 32
        si = half * 8 + lane // 16 + group * 2
        sb = tl.load(RAW + base + 192 + si).to(tl.int32)
        scale = tl.where(sb >= 128, sb - 256, sb)
        db = tl.load(RAW + base + 208).to(tl.uint16) | (tl.load(RAW + base + 209).to(tl.uint16) << 8)
        d = tl.cast(db, tl.float16, bitcast=True).to(tl.float32)
        w = d * scale.to(tl.float32) * quant.to(tl.float32)
        xv = tl.load(X + mi[:, None] * K + bi * 256 + kk[None, :], mi[:, None] < M, 0)
        acc += tl.sum(xv * w[None, :], axis=1)
    tl.store(Y + mi * N + ni, acc, mi < M)

def emit(v):
    print(json.dumps(v, separators=(",", ":"), ensure_ascii=False))

def run_case(reader, target, logical_out, k_size, block_bytes, kernel, fmt, out_rows):
    tensor = next(t for t in reader.tensors if str(t.name) == target)
    raw_all = np.asarray(tensor.data, dtype=np.uint8)
    nb = k_size // 256
    raw = np.ascontiguousarray(raw_all.reshape(logical_out, nb * block_bytes)[:out_rows])
    ref_w = dequantize(raw, tensor.tensor_type).astype(np.float32, copy=False)
    torch.manual_seed(1234)
    x = torch.randn((TOKEN_ROWS, k_size), dtype=torch.float32)
    expected = F.linear(x, torch.from_numpy(ref_w))
    raw_gpu = torch.from_numpy(raw.reshape(-1).copy()).to("cuda")
    x_gpu = x.to("cuda")
    y_gpu = torch.empty((TOKEN_ROWS, out_rows), device="cuda", dtype=torch.float32)
    launch = (triton.cdiv(TOKEN_ROWS, 4), out_rows) if fmt == "Q4_K" else (out_rows, triton.cdiv(TOKEN_ROWS, 4))
    def invoke():
        kernel[launch](raw_gpu, x_gpu, y_gpu, nb, k_size, out_rows, TOKEN_ROWS, num_warps=4)
    invoke()
    torch.cuda.synchronize()
    times = []
    torch.cuda.reset_peak_memory_stats()
    for _ in range(REPEATS):
        start = time.perf_counter()
        invoke()
        torch.cuda.synchronize()
        times.append(time.perf_counter() - start)
    err = (y_gpu.cpu() - expected).abs()
    max_error = float(err.max().item())
    rmse = float(err.square().mean().sqrt().item())
    return {"format":fmt,"shape":{"tokens":TOKEN_ROWS,"out_features":out_rows,"in_features":k_size},
            "max_abs_error":max_error,"rmse":rmse,"median_warm_kernel_seconds":round(statistics.median(times),6),
            "peak_allocated_mb":round(torch.cuda.max_memory_allocated()/1048576,2),
            "pass":max_error <= 2e-4 and bool(torch.isfinite(y_gpu).all().item())}

def main():
    if not torch.cuda.is_available():
        emit({"status":"unavailable","reason":"cuda_unavailable"}); return 2
    try:
        reader = GGUFReader(str(GGUF_PATH), mode="r")
        torch.cuda.reset_peak_memory_stats()
        target = "blocks.0.mlp.fc2.weight"
        tensor = next(t for t in reader.tensors if str(t.name) == target)
        tensor_shape = [int(v) for v in tensor.shape]
        tensor_type = getattr(tensor.tensor_type, "name", str(tensor.tensor_type))
        if tensor_shape != [14336, 5376] or tensor_type not in ("Q4_K", "Q6_K"):
            emit({"status":"unsupported_tensor","tensor":target,"shape":tensor_shape,"quant":tensor_type})
            return 3
        if tensor_type == "Q4_K":
            result = run_case(reader,target,14336,5376,144,_q4k_gemm,"Q4_K",14336)
        else:
            result = run_case(reader,target,14336,5376,210,_q6k_gemm,"Q6_K",14336)
        ok = result["pass"]
        emit({"status":"ok" if ok else "mismatch","device":torch.cuda.get_device_name(0),
              "compute_capability":list(torch.cuda.get_device_capability(0)),"repeats":REPEATS,
              "results":[{k:v for k,v in result.items() if k!="pass"}],
              "all_pass":ok})
        return 0 if ok else 3
    except Exception as exc:
        emit({"status":"error","stage":"full_mlp_fc2_projection_16384_tokens","error":type(exc).__name__,
              "message":str(exc)[-320:].replace("\n"," ")})
        return 4

if __name__ == "__main__":
    raise SystemExit(main())
