#!/usr/bin/env python3
"""Stage 91: exercise the reusable checkpoint-driven block dispatcher."""
from __future__ import annotations
import json
from pathlib import Path
from gguf import GGUFReader
from engine.block_dispatch import build_block_dispatch, dispatch_summary

GGUF_PATH = Path(r"C:\\Users\\User\\PycharmProjects\\pythonProject\\models\\diffusion_models\\minimax_h3_fl2va_hyperflow_flash_14b-Q4_K_M.gguf")

def emit(value): print(json.dumps(value, separators=(",", ":")))

def main():
    try:
        reader = GGUFReader(str(GGUF_PATH), mode="r")
        tensors = {str(t.name): t for t in reader.tensors}
        blocks = build_block_dispatch(tensors)
        cases = []
        for i in (1, 2, 3, 46):
            b = blocks[i]
            cases.append({"block": i, "layout": b.layout,
                          "projection_modes": [b.qkv.mode, b.out.mode, b.fc1.mode, b.fc2.mode],
                          "factor_ranks": {p.name: p.rank for p in (b.qkv.factors if b.qkv.mode == "factorized" else ()) + (b.out,b.fc1,b.fc2) if p.rank is not None}})
        summary = dispatch_summary(blocks)
        emit({"status":"ok", **summary, "projection_cases":cases})
        return 0
    except Exception as exc:
        emit({"status":"error","error":type(exc).__name__,"message":str(exc)[-180:]})
        return 1

if __name__ == "__main__":
    raise SystemExit(main())
