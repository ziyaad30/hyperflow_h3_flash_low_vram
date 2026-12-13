"""Focused parity check for the bounded-tile HyperFlow Triton linear path."""
from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from gguf import GGUFReader
from gguf.quants import dequantize

from runtime.h3_block_loader import TensorRef
from runtime.h3_triton_gemm import triton_linear


GGUF_PATH = Path(r"C:\Users\User\PycharmProjects\pythonProject\models\diffusion_models\minimax_h3_fl2va_hyperflow_flash_14b-Q4_K_M.gguf")
TOKEN_ROWS = 64
TILE_ROWS = 128


def emit(value: dict) -> None:
    print(json.dumps(value, separators=(",", ":")), flush=True)


def check(reader, name: str, rows: int, cols: int, quant: str) -> dict:
    tensor = next(t for t in reader.tensors if str(t.name) == name)
    ref = TensorRef(name, tensor, quant)
    raw = np.asarray(tensor.data, dtype=np.uint8).reshape(rows, -1)
    torch.manual_seed(1234)
    x = torch.randn((TOKEN_ROWS, cols), dtype=torch.float32, device="cuda")

    start = time.perf_counter()
    reference_weight = dequantize(np.ascontiguousarray(raw), tensor.tensor_type)
    reference_weight = torch.from_numpy(np.asarray(reference_weight, dtype=np.float32).copy())
    expected = F.linear(x.cpu(), reference_weight).to("cuda")
    del reference_weight

    torch.cuda.reset_peak_memory_stats()
    actual = triton_linear(x, ref, rows, cols, tile_rows=TILE_ROWS)
    torch.cuda.synchronize()
    elapsed = time.perf_counter() - start
    error = (actual.float() - expected.float()).abs()
    max_error = float(error.max().item())
    rmse = float(error.square().mean().sqrt().item())
    return {
        "name": name,
        "quant": quant,
        "shape": [rows, cols],
        "tile_rows": TILE_ROWS,
        "max_abs_error": max_error,
        "rmse": rmse,
        "elapsed_s": round(elapsed, 3),
        "peak_vram_mib": round(torch.cuda.max_memory_allocated() / 1048576, 1),
        "pass": max_error <= 2e-4 and bool(torch.isfinite(actual).all().item()),
    }


def main() -> int:
    if not torch.cuda.is_available():
        emit({"status": "unavailable", "reason": "cuda_unavailable"})
        return 2
    try:
        reader = GGUFReader(str(GGUF_PATH), mode="r")
        results = [
            check(reader, "blocks.10.attn.k_proj.down.weight", 256, 5376, "Q4_K"),
            check(reader, "blocks.0.attn.out_proj.weight", 5376, 7168, "Q6_K"),
        ]
        passed = all(item["pass"] for item in results)
        emit({
            "status": "pass" if passed else "mismatch",
            "device": torch.cuda.get_device_name(0),
            "compute_capability": list(torch.cuda.get_device_capability(0)),
            "results": results,
        })
        return 0 if passed else 3
    except Exception as exc:
        emit({
            "status": "error",
            "error": type(exc).__name__,
            "message": str(exc)[-350:].replace("\n", " "),
        })
        return 4


if __name__ == "__main__":
    raise SystemExit(main())
