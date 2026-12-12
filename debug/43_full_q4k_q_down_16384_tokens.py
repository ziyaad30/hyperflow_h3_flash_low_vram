#!/usr/bin/env python3
"""Stage 43 (corrected): complete Q4_K factorised Q-projection down matrix at 16,384 tokens, using GGUF logical shape [512,5376]."""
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
Q4_OUT_ROWS = 512
Q4_IN_FEATURES = 5376  # GGUF tensor dimensions [5376, 512] => logical [512, 5376]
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
        q_tensor = next(t for t in reader.tensors if str(t.name) == "blocks.10.attn.q_proj.down.weight")
        q_raw_bytes = int(np.asarray(q_tensor.data).size)
        expected_bytes = Q4_OUT_ROWS * (Q4_IN_FEATURES // 256) * 144
        if q_raw_bytes != expected_bytes:
            raise ValueError(f"Q-projection payload mismatch for logical [512,5376]: actual={q_raw_bytes}, expected={expected_bytes}")
        q4 = run_case(reader,"blocks.10.attn.q_proj.down.weight",Q4_OUT_ROWS,Q4_IN_FEATURES,144,_q4k_gemm,"Q4_K",Q4_OUT_ROWS)
        ok = q4["pass"]
        emit({"status":"ok" if ok else "mismatch","device":torch.cuda.get_device_name(0),
              "compute_capability":list(torch.cuda.get_device_capability(0)),"repeats":REPEATS,
              "results":[{k:v for k,v in q4.items() if k!="pass"}],
              "all_pass":ok})
        return 0 if ok else 3
    except Exception as exc:
        emit({"status":"error","stage":"full_q4k_factorised_q_down_16384_tokens","error":type(exc).__name__,
              "message":str(exc)[-320:].replace("\n"," ")})
        return 4

if __name__ == "__main__":
    raise SystemExit(main())
