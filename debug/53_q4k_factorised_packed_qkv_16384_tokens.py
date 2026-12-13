#!/usr/bin/env python3
"""Stage 53: packed Q4_K factorised QKV composition at 16,384 tokens."""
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
def _q4k_gemm(RAW, X, Y, NB: tl.constexpr, K: tl.constexpr, N: tl.constexpr, M: tl.constexpr, Y_STRIDE: tl.constexpr, Y_OFFSET: tl.constexpr):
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
    tl.store(Y + mi * Y_STRIDE + Y_OFFSET + ni, acc, mi < M)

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
        specs = [
            ("q", 512, "blocks.10.attn.q_proj.down.weight", "blocks.10.attn.q_proj.up.weight"),
            ("k", 256, "blocks.10.attn.k_proj.down.weight", "blocks.10.attn.k_proj.up.weight"),
            ("v", 512, "blocks.10.attn.v_proj.down.weight", "blocks.10.attn.v_proj.up.weight"),
        ]
        loaded = {}
        for label, rank, down_name, up_name in specs:
            down_raw, down_w = load_q4k(reader, down_name, rank, 5376)
            up_raw, up_w = load_q4k(reader, up_name, 7168, rank)
            loaded[label] = (rank, down_raw, down_w, up_raw, up_w)
        x_gpu = x.to("cuda")
        # Reuse one rank-sized scratch buffer; retain all three projected outputs for QKV assembly.
        scratch = {512: torch.empty((TOKEN_ROWS, 512), device="cuda", dtype=torch.float32),
                   256: torch.empty((TOKEN_ROWS, 256), device="cuda", dtype=torch.float32)}
        packed_qkv = torch.empty((TOKEN_ROWS, 3 * 7168), device="cuda", dtype=torch.float32)
        grids = {label: (triton.cdiv(TOKEN_ROWS, 4), 7168) for label, *_ in specs}
        def invoke():
            for label, rank, *_ in specs:
                _, down_raw, _, up_raw, _ = loaded[label]
                _q4k_gemm[(triton.cdiv(TOKEN_ROWS, 4), rank)](
                    down_raw, x_gpu, scratch[rank], 21, 5376, rank, TOKEN_ROWS, rank, 0, num_warps=4)
                offset = {"q":0,"k":7168,"v":14336}[label]
                _q4k_gemm[grids[label]](
                    up_raw, scratch[rank], packed_qkv, rank // 256, rank, 7168, TOKEN_ROWS,
                    3 * 7168, offset, num_warps=4)
        invoke()
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        times = []
        for _ in range(REPEATS):
            t0 = time.perf_counter()
            invoke()
            torch.cuda.synchronize()
            times.append(time.perf_counter() - t0)
        results = []
        all_ok = True
        for label, rank, *_ in specs:
            _, _, down_w, _, up_w = loaded[label]
            expected = F.linear(F.linear(x, down_w), up_w)
            offset = {"q":0,"k":7168,"v":14336}[label]
            actual = packed_qkv[:, offset:offset + 7168].cpu()
            err = (actual - expected).abs()
            max_error = float(err.max().item())
            rmse = float(err.square().mean().sqrt().item())
            passed = max_error <= 2e-4 and bool(torch.isfinite(actual).all().item())
            all_ok = all_ok and passed
            results.append({"projection":label,"rank":rank,"max_abs_error":max_error,"rmse":rmse,"pass":passed})
        emit({"status":"ok" if all_ok else "mismatch","device":torch.cuda.get_device_name(0),
              "compute_capability":list(torch.cuda.get_device_capability(0)),"repeats":REPEATS,
              "tokens":TOKEN_ROWS,"input_features":5376,"output_features_per_projection":7168,
              "operation":"packed_qkv_q_down_up_then_k_down_up_then_v_down_up",
              "median_warm_kernel_seconds":round(statistics.median(times),6),
              "peak_allocated_mb":round(torch.cuda.max_memory_allocated()/1048576,2),
              "packed_output_shape":[TOKEN_ROWS,3 * 7168],"results":results,"all_pass":all_ok})
        return 0 if all_ok else 3
    except Exception as exc:
        emit({"status":"error","stage":"q4k_factorised_packed_qkv_composition_16384_tokens","error":type(exc).__name__,
              "message":str(exc)[-320:].replace("\\n"," ")})
        return 4

if __name__ == "__main__":
    raise SystemExit(main())
