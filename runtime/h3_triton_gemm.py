"""Standalone Q4_K/Q6_K Triton fused decode+linear kernels (SM75 compatible).

Projection payloads are staged from the memory-mapped GGUF in bounded output-row
tiles. This keeps the full packed matrix off the GPU while retaining the H3
checkpoint's existing quantized GEMM math.
"""
from __future__ import annotations

import warnings

import numpy as np
import torch
import triton
import triton.language as tl


@triton.jit
def _q4k_linear(
    RAW, X, Y,
    NB: tl.constexpr, K: tl.constexpr, TILE_N: tl.constexpr,
    OUT_N: tl.constexpr, ROW_START: tl.constexpr, M: tl.constexpr,
):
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
        xv = tl.load(X + mi[:, None] * K + bi * 256 + kk[None, :], mi[:, None] < M, 0).to(tl.float32)
        acc += tl.sum(xv * w[None, :], axis=1)
    tl.store(Y + mi * OUT_N + ROW_START + ni, acc, mi < M)


@triton.jit
def _q6k_linear(
    RAW, X, Y,
    NB: tl.constexpr, K: tl.constexpr, TILE_N: tl.constexpr,
    OUT_N: tl.constexpr, ROW_START: tl.constexpr, M: tl.constexpr,
):
    mi = tl.program_id(1) * 4 + tl.arange(0, 4)
    ni = tl.program_id(0)
    kk = tl.arange(0, 256)
    half = kk // 128
    local = kk % 128
    lane = local % 32
    group = local // 32
    qlo = half * 64 + lane + (group % 2) * 32
    acc = tl.zeros((4,), tl.float32)
    for bi in range(NB):
        base = ni * (NB * 210) + bi * 210
        qlb = tl.load(RAW + base + qlo).to(tl.int32)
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
        xv = tl.load(X + mi[:, None] * K + bi * 256 + kk[None, :], mi[:, None] < M, 0).to(tl.float32)
        acc += tl.sum(xv * w[None, :], axis=1)
    tl.store(Y + mi * OUT_N + ROW_START + ni, acc, mi < M)


def triton_linear(
    x: torch.Tensor,
    ref,
    rows: int,
    cols: int,
    *,
    tile_rows: int = 128,
) -> torch.Tensor:
    """Apply a quantized linear while transferring at most one row tile."""
    qname = ref.quant
    block_bytes = {"Q4_K": 144, "Q6_K": 210}.get(qname)
    if block_bytes is None:
        raise TypeError("Triton linear supports Q4_K/Q6_K only")
    if cols % 256:
        raise ValueError("Triton quant input width must be divisible by 256")
    if isinstance(tile_rows, bool) or int(tile_rows) <= 0:
        raise ValueError("tile_rows must be a positive integer")

    # Preserve native activation dtype where the GPU supports BF16 loads.
    # Turing (SM75, including GTX 1650) uses the established FP32 staging
    # path because native CUDA BF16 conversion is not supported there.
    bf16_fallback = (
        x.is_cuda
        and x.dtype == torch.bfloat16
        and torch.cuda.get_device_capability(x.device)[0] < 8
    )
    if bf16_fallback:
        m = x.reshape(-1, cols).to(torch.float32).contiguous()
        output_dtype = torch.float32
    else:
        m = x.reshape(-1, cols).contiguous()
        output_dtype = x.dtype
    raw_matrix = np.asarray(ref.tensor.data, dtype=np.uint8).reshape(rows, -1)
    expected_row_bytes = (cols // 256) * block_bytes
    if raw_matrix.shape != (rows, expected_row_bytes):
        raise ValueError(f"packed tensor size mismatch: {ref.name}")

    # Accumulate in FP32 inside Triton. Store in native activation dtype on
    # supported GPUs; keep FP32 output on SM75 before the final cast.
    y = torch.empty((m.shape[0], rows), device=x.device, dtype=output_dtype)
    nb = cols // 256
    tile_rows = int(tile_rows)

    # Allocate one bounded CUDA staging buffer per linear invocation. Every
    # tile copy and its Triton consumer are queued on the current stream, so
    # the next tile cannot overwrite this buffer until the prior kernel has
    # consumed it. This avoids a fresh CUDA allocation/free for every tile and
    # remains safe for concurrent calls because the scratch buffer is local.
    staging_capacity = min(tile_rows, rows) * expected_row_bytes
    raw_staging = torch.empty(
        (staging_capacity,), device=x.device, dtype=torch.uint8
    )

    for row_start in range(0, rows, tile_rows):
        row_stop = min(row_start + tile_rows, rows)
        raw_tile_np = raw_matrix[row_start:row_stop]
        if not raw_tile_np.flags.c_contiguous:
            raw_tile_np = np.ascontiguousarray(raw_tile_np)
        with warnings.catch_warnings():
            warnings.filterwarnings(
                "ignore",
                message="The given NumPy array is not writable.*",
                category=UserWarning,
            )
            raw_tile_cpu = torch.from_numpy(raw_tile_np.reshape(-1))
        tile_n = row_stop - row_start
        tile_bytes = tile_n * expected_row_bytes
        raw_tile = raw_staging[:tile_bytes]
        raw_tile.copy_(raw_tile_cpu)

        if qname == "Q4_K":
            _q4k_linear[
                (triton.cdiv(m.shape[0], 4), tile_n)
            ](
                raw_tile, m, y, nb, cols, tile_n, rows, row_start,
                m.shape[0], num_warps=4,
            )
        else:
            _q6k_linear[
                (tile_n, triton.cdiv(m.shape[0], 4))
            ](
                raw_tile, m, y, nb, cols, tile_n, rows, row_start,
                m.shape[0], num_warps=4,
            )
        del raw_tile_cpu, raw_tile_np, raw_tile

    result = y.reshape(*x.shape[:-1], rows)
    return result.to(x.dtype) if bf16_fallback else result
