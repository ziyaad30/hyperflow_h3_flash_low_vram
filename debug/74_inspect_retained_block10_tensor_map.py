#!/usr/bin/env python3
"""Stage 74: map every stored tensor in representative retained GGUF block 10."""
from __future__ import annotations

import json
from pathlib import Path

from gguf import GGUFReader

GGUF_PATH = Path(
    r"C:\Users\User\PycharmProjects\pythonProject\models\diffusion_models"
    r"\minimax_h3_fl2va_hyperflow_flash_14b-Q4_K_M.gguf"
)
BLOCK_PREFIX = "blocks.10."


def main() -> int:
    try:
        if not GGUF_PATH.is_file():
            print(json.dumps({"status": "waiting_for_gguf"}, separators=(",", ":")))
            return 2

        reader = GGUFReader(str(GGUF_PATH), mode="r")
        tensors = [t for t in reader.tensors if str(t.name).startswith(BLOCK_PREFIX)]
        by_name = {str(t.name): t for t in tensors}
        rows = []
        factor_pairs = []
        missing_pairs = []

        for tensor in tensors:
            name = str(tensor.name)
            shape = [int(x) for x in tensor.shape]
            logical = list(reversed(shape))
            kind = getattr(tensor.tensor_type, "name", str(tensor.tensor_type))
            rows.append({
                "name": name.removeprefix(BLOCK_PREFIX),
                "shape": logical,
                "type": kind,
                "bytes": int(tensor.data.nbytes),
            })

        stems = sorted({
            name.rsplit(".", 2)[0]
            for name in by_name
            if name.endswith((".down.weight", ".up.weight"))
        })
        for stem in stems:
            down_name, up_name = stem + ".down.weight", stem + ".up.weight"
            down, up = by_name.get(down_name), by_name.get(up_name)
            if down is None or up is None:
                missing_pairs.append(stem.removeprefix(BLOCK_PREFIX))
                continue
            down_shape = list(reversed([int(x) for x in down.shape]))
            up_shape = list(reversed([int(x) for x in up.shape]))
            factor_pairs.append({
                "name": stem.removeprefix(BLOCK_PREFIX),
                "down": down_shape,
                "up": up_shape,
                "rank_match": down_shape[0] == up_shape[1],
                "logical_linear": [down_shape[1], up_shape[0]],
            })

        rows.sort(key=lambda x: x["name"])
        factor_pairs.sort(key=lambda x: x["name"])
        ok = bool(tensors) and not missing_pairs and all(x["rank_match"] for x in factor_pairs)
        print(json.dumps({
            "status": "ok" if ok else "invalid",
            "block": 10,
            "tensor_count": len(rows),
            "tensors": rows[:32],
            "truncated": max(0, len(rows) - 32),
            "factor_pairs": factor_pairs,
            "missing_factor_pairs": missing_pairs,
        }, separators=(",", ":"), ensure_ascii=False))
        return 0 if ok else 3
    except Exception as exc:
        print(json.dumps({
            "status": "error",
            "stage": "block10_tensor_map",
            "error": type(exc).__name__,
            "message": str(exc)[-180:].replace("\n", " "),
        }, separators=(",", ":")))
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
