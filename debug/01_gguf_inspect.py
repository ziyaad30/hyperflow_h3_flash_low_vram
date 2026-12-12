#!/usr/bin/env python3
"""Compact, read-only inventory of the local MiniMax-H3 HyperFlow FL2VA GGUF."""
from __future__ import annotations

import json
import re
from collections import Counter

from pathlib import Path

GGUF_PATH = Path(
    r"C:\Users\User\PycharmProjects\pythonProject\models\diffusion_models"
    r"\minimax_h3_fl2va_hyperflow_flash_14b-Q4_K_M.gguf"
)
LAYER_RE = re.compile(r"(?:^|\.)(?:layers|blocks|transformer_blocks|double_blocks)\.(\d+)(?:\.|$)", re.I)
IMPORTANT = ("proj_in", "proj_out", "qkv", "audio_proj", "context_embed",
             "time_embed", "endpoint", "adaln", "mlp", "feed_forward")


def emit(data: dict) -> None:
    print(json.dumps(data, separators=(",", ":"), ensure_ascii=False))


def main() -> int:
    if not GGUF_PATH.is_file():
        emit({"status": "waiting_for_gguf", "file": GGUF_PATH.name})
        return 2

    try:
        from gguf import GGUFReader
    except Exception as exc:
        emit({"status": "error", "stage": "import", "error": type(exc).__name__})
        return 3

    try:
        reader = GGUFReader(str(GGUF_PATH), mode="r")
        tensors = reader.tensors
        fields = reader.fields
    except Exception as exc:
        emit({"status": "error", "stage": "read", "error": type(exc).__name__})
        return 4

    type_counts = Counter()
    layer_ids = set()
    key_shapes = []
    for tensor in tensors:
        name = str(tensor.name)
        kind = getattr(tensor.tensor_type, "name", str(tensor.tensor_type))
        type_counts[kind] += 1
        match = LAYER_RE.search(name)
        if match:
            layer_ids.add(int(match.group(1)))
        if len(key_shapes) < 12 and any(term in name.lower() for term in IMPORTANT):
            key_shapes.append({"n": name, "s": [int(x) for x in tensor.shape], "q": kind})

    metadata = {}
    wanted = ("general.architecture", "general.name", "general.file_type",
              "block_count", "embedding_length", "attention.head_count",
              "feed_forward_length")
    for key, field in fields.items():
        key = str(key)
        if any(term in key.lower() for term in wanted) and len(metadata) < 8:
            try:
                value = field.contents()
                if hasattr(value, "tolist"):
                    value = value.tolist()
                if isinstance(value, (str, int, float, bool)):
                    metadata[key] = value
                elif isinstance(value, (list, tuple)):
                    metadata[key] = list(value[:8])
            except Exception:
                pass

    ids = sorted(layer_ids)
    emit({
        "status": "ok",
        "file": GGUF_PATH.name,
        "size_gib": round(GGUF_PATH.stat().st_size / (1024 ** 3), 2),
        "tensor_count": len(tensors),
        "quant_types": dict(sorted(type_counts.items())),
        "layers": {"count": len(ids), "first": ids[:4], "last": ids[-4:]},
        "metadata": metadata,
        "key_shapes": key_shapes,
    })
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
