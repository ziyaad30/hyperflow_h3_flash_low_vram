#!/usr/bin/env python3
"""Inspect a MiniMax-H3 HyperFlow FL2VA GGUF without loading weights onto the GPU.

Run from the repository root:
    python debug/01_gguf_inspect.py
    python debug/01_gguf_inspect.py "D:/models/minimax_h3_fl2va_hyperflow_flash_14b-Q4_K_M.gguf"
    python debug/01_gguf_inspect.py --all-tensors "path/to/model.gguf"

Read-only diagnostic: no model tensor materialization, GPU allocation, or file writes.
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

EXPECTED_NAME = "minimax_h3_fl2va_hyperflow_flash_14b-Q4_K_M.gguf"
LAYER_RE = re.compile(r"(?:^|\.)(?:layers|blocks|transformer_blocks|double_blocks)\.(\d+)(?:\.|$)", re.I)
IMPORTANT_TERMS = (
    "proj_in", "proj_out", "qkv", "to_q", "to_k", "to_v", "attn",
    "audio_proj", "context_embed", "time_embed", "endpoint", "adaln",
    "norm", "mlp", "ff", "feed_forward", "patch", "token_refiner",
)


def json_value(value: Any) -> Any:
    if hasattr(value, "tolist"):
        value = value.tolist()
    if isinstance(value, (str, int, float, bool)) or value is None:
        return value
    if isinstance(value, (list, tuple)):
        return [json_value(v) for v in value[:16]]
    return str(value)[:240]


def locate_file(explicit: str | None) -> Path:
    if explicit:
        path = Path(explicit).expanduser()
        if path.is_file():
            return path.resolve()
        raise FileNotFoundError(f"GGUF not found: {path}")

    candidates = [
        Path(r"C:\Users\User\PycharmProjects\pythonProject\models\diffusion_models\minimax_h3_fl2va_hyperflow_flash_14b-Q4_K_M.gguf"),
        Path(EXPECTED_NAME),
        Path("fl2va_gguf") / EXPECTED_NAME,
        Path("models") / EXPECTED_NAME,
        Path("models") / "diffusion_models" / EXPECTED_NAME,
    ]
    for path in candidates:
        if path.is_file():
            return path.resolve()

    raise FileNotFoundError(
        f"Could not auto-find {EXPECTED_NAME}. Pass its full path as the first argument."
    )


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("gguf", nargs="?", help="Path to the downloaded FL2VA GGUF")
    parser.add_argument("--all-tensors", action="store_true", help="Include every tensor record")
    parser.add_argument("--limit", type=int, default=48, help="Maximum focused tensor records (default: 48)")
    args = parser.parse_args()

    try:
        path = locate_file(args.gguf)
    except FileNotFoundError as exc:
        print(json.dumps({"status": "waiting_for_gguf", "error": str(exc)}, indent=2))
        return 2

    try:
        from gguf import GGUFReader
    except Exception as exc:
        print(json.dumps({"status": "error", "stage": "import_gguf", "error": str(exc)}, indent=2))
        return 3

    try:
        reader = GGUFReader(str(path), mode="r")
        tensors = list(reader.tensors)
        fields = reader.fields
    except Exception as exc:
        print(json.dumps({
            "status": "error",
            "stage": "read_gguf",
            "file": str(path),
            "error": f"{type(exc).__name__}: {exc}",
        }, indent=2))
        return 4

    type_counts: Counter[str] = Counter()
    layer_counts: dict[int, int] = defaultdict(int)
    focus: list[dict[str, Any]] = []
    factorised: list[str] = []
    endpoint: list[str] = []
    all_records: list[dict[str, Any]] = []

    for tensor in tensors:
        name = str(tensor.name)
        raw_type = tensor.tensor_type
        type_name = getattr(raw_type, "name", str(raw_type))
        type_counts[type_name] += 1

        shape = [int(x) for x in tensor.shape]
        record = {"name": name, "shape": shape, "type": type_name}
        all_records.append(record)

        match = LAYER_RE.search(name)
        if match:
            layer_counts[int(match.group(1))] += 1

        if name.endswith(".down.weight") or name.endswith(".up.weight"):
            if len(factorised) < 100:
                factorised.append(name)
        if "endpoint" in name.lower() and len(endpoint) < 40:
            endpoint.append(name)

        if any(term in name.lower() for term in IMPORTANT_TERMS):
            if len(focus) < max(1, args.limit):
                focus.append(record)

    metadata: dict[str, Any] = {}
    metadata_terms = (
        "general.architecture", "general.name", "general.file_type",
        "general.quantization_version", "block_count", "embedding_length",
        "attention.head_count", "attention.head_count_kv", "context_length",
        "feed_forward_length", "vocab_size", "rope",
    )
    for key, field in fields.items():
        key_s = str(key)
        if not any(term in key_s.lower() for term in metadata_terms):
            continue
        try:
            content = field.contents()
            metadata[key_s] = json_value(content)
        except Exception:
            metadata[key_s] = "<present; value could not be decoded>"

    layer_ids = sorted(layer_counts)
    layer_summary = {
        "detected_layer_count": len(layer_ids),
        "first_ids": layer_ids[:12],
        "last_ids": layer_ids[-12:],
        "missing_ids_within_range": (
            [i for i in range(layer_ids[0], layer_ids[-1] + 1) if i not in layer_counts]
            if layer_ids else []
        ),
        "tensor_counts_first_8": {str(i): layer_counts[i] for i in layer_ids[:8]},
    }

    output: dict[str, Any] = {
        "status": "ok",
        "file": str(path),
        "file_size_gib": round(path.stat().st_size / (1024 ** 3), 3),
        "reader_mode": "read-only memory map; no GPU tensors created",
        "metadata": metadata,
        "tensor_count": len(tensors),
        "quantization_type_counts": dict(sorted(type_counts.items())),
        "layer_summary": layer_summary,
        "factorised_tensor_names_sample": factorised,
        "endpoint_tensor_names_sample": endpoint,
        "important_tensor_sample": focus,
    }
    if args.all_tensors:
        output["all_tensors"] = all_records

    print(json.dumps(output, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
