"""Read-only GGUF layout report focused on the consistently fast middle blocks.

This script only reads GGUF tensor metadata and mapped payload sizes. It does not
instantiate transformer blocks, allocate CUDA tensors, or modify generation code.
"""
from __future__ import annotations

import json
from pathlib import Path

from gguf import GGUFReader
from engine.block_dispatch import build_block_dispatch

GGUF_PATH = Path(
    r"C:\Users\User\PycharmProjects\pythonProject\models\diffusion_models\minimax_h3_fl2va_hyperflow_flash_14b-Q4_K_M.gguf"
)
FOCUS_BLOCKS = tuple(range(8, 23))


def emit(value) -> None:
    print(json.dumps(value, separators=(",", ":"), ensure_ascii=False), flush=True)


def projection_info(spec, tensors: dict, prefix: str) -> dict:
    if spec.mode == "fused":
        names = [prefix + "attn.qkv_proj.weight"]
        quant = spec.quant
        rank = None
    elif spec.mode == "factorized" and spec.name == "qkv":
        names = []
        quant = spec.quant
        rank = {part.name: part.rank for part in spec.factors}
        for part in ("q", "k", "v"):
            names.extend((prefix + f"attn.{part}_proj.down.weight",
                          prefix + f"attn.{part}_proj.up.weight"))
    else:
        stem = {"out": "attn.out_proj", "fc1": "mlp.fc1", "fc2": "mlp.fc2"}[spec.name]
        if spec.mode == "factorized":
            names = [prefix + stem + ".down.weight", prefix + stem + ".up.weight"]
            rank = spec.rank
        else:
            names = [prefix + stem + ".weight"]
            rank = None
        quant = spec.quant
    size = sum(int(tensors[name].data.nbytes) for name in names)
    return {"mode": spec.mode, "q": quant, "r": rank, "mib": round(size / 1048576, 2)}


def main() -> int:
    try:
        reader = GGUFReader(str(GGUF_PATH), mode="r")
        tensors = {str(t.name): t for t in reader.tensors}
        blocks = build_block_dispatch(tensors)
        focus = []
        groups: dict[str, list[int]] = {}
        for block in blocks:
            groups.setdefault(block.layout, []).append(block.index)
            if block.index not in FOCUS_BLOCKS:
                continue
            prefix = f"blocks.{block.index}."
            qkv = projection_info(block.qkv, tensors, prefix)
            out = projection_info(block.out, tensors, prefix)
            fc1 = projection_info(block.fc1, tensors, prefix)
            fc2 = projection_info(block.fc2, tensors, prefix)
            focus.append({
                "b": block.index,
                "layout": block.layout,
                "qkv": qkv,
                "out": out,
                "fc1": fc1,
                "fc2": fc2,
                "proj_mib": round(sum(x["mib"] for x in (qkv, out, fc1, fc2)), 2),
            })
        emit({
            "status": "ok",
            "blocks": len(blocks),
            "focus_range": [FOCUS_BLOCKS[0], FOCUS_BLOCKS[-1]],
            "focus": focus,
            "layout_groups": [{"layout": key, "blocks": value} for key, value in groups.items()],
            "cuda_used": False,
            "generation_code_modified": False,
        })
        return 0
    except Exception as exc:
        emit({"status": "error", "error": type(exc).__name__, "message": str(exc)[-220:]})
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
