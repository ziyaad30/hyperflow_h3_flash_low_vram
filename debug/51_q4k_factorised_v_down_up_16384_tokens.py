#!/usr/bin/env python3
"""Stage 51: sequential Q4_K factorised V-projection down+up composition at 16,384 tokens."""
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
Q4_OUT_ROWS = 512  # V down rank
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

def load_q4k(reader, name, out_features, in_features):
    tensor = next(t for t in reader.tensors if str(t.name) == name)
    raw_all = np.asarray(tensor.data, dtype=np.uint8)
    expected_bytes = out_features * (in_features // 256) * 144
    actual_bytes = int(raw_all.size)
    if actual_bytes != expected_bytes:
        raise ValueError(f"{name} payload mismatch: actual={actual_bytes}, expected={expected_bytes}")
    raw = np.ascontiguousarray(raw_all.reshape(out_features, (in_features // 256) * 144))
    weights = dequantize(raw, tensor.tensor_type).astype(np.float32, copy=False)
    return torch.from_numpy(raw.reshape(-1).copy()).to("cuda"), torch.from_numpy(weights)

def main():
    if not torch.cuda.is_available():
        emit({"status":"unavailable","reason":"cuda_unavailable"}); return 2
    try:
        reader = GGUFReader(str(GGUF_PATH), mode="r")
        torch.manual_seed(1234)
        x = torch.randn((TOKEN_ROWS, 5376), dtype=torch.float32)
        down_ref_raw, down_w = load_q4k(reader, "blocks.10.attn.v_proj.down.weight", 512, 5376)
        up_ref_raw, up_w = load_q4k(reader, "blocks.10.attn.v_proj.up.weight", 7168, 512)

        # Sequential PyTorch reference uses the two independently dequantized GGUF matrices.
        expected_hidden = F.linear(x, down_w)
        expected = F.linear(expected_hidden, up_w)

        x_gpu = x.to("cuda")
        hidden_gpu = torch.empty((TOKEN_ROWS, 512), device="cuda", dtype=torch.float32)
        output_gpu = torch.empty((TOKEN_ROWS, 7168), device="cuda", dtype=torch.float32)
        down_grid = (triton.cdiv(TOKEN_ROWS, 4), 512)
        up_grid = (triton.cdiv(TOKEN_ROWS, 4), 7168)

        def invoke():
            _q4k_gemm[down_grid](down_ref_raw, x_gpu, hidden_gpu, 21, 5376, 512, TOKEN_ROWS, num_warps=4)
            _q4k_gemm[up_grid](up_ref_raw, hidden_gpu, output_gpu, 2, 512, 7168, TOKEN_ROWS, num_warps=4)

        invoke()
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        times = []
        for _ in range(REPEATS):
            start = time.perf_counter()
            invoke()
            torch.cuda.synchronize()
            times.append(time.perf_counter() - start)

        err = (output_gpu.cpu() - expected).abs()
        max_error = float(err.max().item())
        rmse = float(err.square().mean().sqrt().item())
        ok = max_error <= 2e-4 and bool(torch.isfinite(output_gpu).all().item())
        emit({"status":"ok" if ok else "mismatch","device":torch.cuda.get_device_name(0),
              "compute_capability":list(torch.cuda.get_device_capability(0)),"repeats":REPEATS,
              "results":[{"format":"Q4_K","operation":"v_down_then_v_up","shape":{"tokens":TOKEN_ROWS,"input_features":5376,"rank":512,"output_features":7168},
                          "max_abs_error":max_error,"rmse":rmse,
                          "median_warm_kernel_seconds":round(statistics.median(times),6),
                          "peak_allocated_mb":round(torch.cuda.max_memory_allocated()/1048576,2)}],
              "all_pass":ok})
        return 0 if ok else 3
    except Exception as exc:
        emit({"status":"error","stage":"q4k_factorised_v_down_up_16384_tokens","error":type(exc).__name__,
              "message":str(exc)[-320:].replace("\n"," ")})
        return 4

if __name__ == "__main__":
    raise SystemExit(main())
