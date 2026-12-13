"""Inspect HyperFlow H3 FL2VA GGUF projection layout and correlate optional run timings.

Run from PyCharm or the repository root. No weights are dequantized and no CUDA
context is created; the script only reads GGUF tensor metadata/payload sizes.
To add timings, save the test.py JSONL console output as test/h3_run.jsonl.
"""
from __future__ import annotations

import json
import re
import statistics
from collections import defaultdict
from pathlib import Path
from typing import Any

from gguf import GGUFReader

ROOT = Path(__file__).resolve().parents[1]
GGUF_PATH = Path(
    r"C:\Users\User\PycharmProjects\pythonProject\models\diffusion_models"
    r"\minimax_h3_fl2va_hyperflow_flash_14b-Q4_K_M.gguf"
)
TIMING_LOG = Path(__file__).resolve().parent / "h3_run.jsonl"

LOGICAL_BLOCK_COUNT = 50
DROPPED_LOGICAL_BLOCKS = (6, 21, 22)
BLOCK_RE = re.compile(r"^blocks\.(\d+)\.")


def emit(event: str, **fields: Any) -> None:
    print(json.dumps({"event": event, **fields}, separators=(",", ":"), default=str), flush=True)


def quant_name(tensor: Any) -> str:
    return getattr(tensor.tensor_type, "name", str(tensor.tensor_type))


def mib(value: int) -> float:
    return round(value / (1024 * 1024), 2)


def logical_index(stored_index: int) -> int:
    retained = [
        i for i in range(LOGICAL_BLOCK_COUNT)
        if i not in set(DROPPED_LOGICAL_BLOCKS)
    ]
    if stored_index < 0 or stored_index >= len(retained):
        raise ValueError(f"Unexpected stored block index: {stored_index}")
    return retained[stored_index]


def linear_layout(tensors: dict[str, Any], prefix: str, stem: str) -> dict[str, Any]:
    dense_name = prefix + stem + ".weight"
    down_name = prefix + stem + ".down.weight"
    up_name = prefix + stem + ".up.weight"

    if dense_name in tensors:
        t = tensors[dense_name]
        return {
            "kind": "dense",
            "quant": quant_name(t),
            "shape": [int(x) for x in t.shape],
            "mib": mib(int(t.data.nbytes)),
        }

    if down_name in tensors and up_name in tensors:
        down, up = tensors[down_name], tensors[up_name]
        return {
            "kind": "factorized",
            "rank": int(down.shape[-1]),
            "down_quant": quant_name(down),
            "up_quant": quant_name(up),
            "down_shape": [int(x) for x in down.shape],
            "up_shape": [int(x) for x in up.shape],
            "mib": mib(int(down.data.nbytes) + int(up.data.nbytes)),
        }

    present = [name for name in (dense_name, down_name, up_name) if name in tensors]
    raise KeyError(f"Incomplete {stem} projection at {prefix}: {present}")


def block_layout(tensors: dict[str, Any], stored: int) -> dict[str, Any]:
    prefix = f"blocks.{stored}."
    fused_name = prefix + "attn.qkv_proj.weight"

    if fused_name in tensors:
        qkv = {
            "kind": "fused",
            "quant": quant_name(tensors[fused_name]),
            "shape": [int(x) for x in tensors[fused_name].shape],
            "mib": mib(int(tensors[fused_name].data.nbytes)),
        }
    else:
        qkv = {
            "kind": "separate",
            "q": linear_layout(tensors, prefix, "attn.q_proj"),
            "k": linear_layout(tensors, prefix, "attn.k_proj"),
            "v": linear_layout(tensors, prefix, "attn.v_proj"),
        }

    out = linear_layout(tensors, prefix, "attn.out_proj")
    fc1 = linear_layout(tensors, prefix, "mlp.fc1")
    fc2 = linear_layout(tensors, prefix, "mlp.fc2")

    def short(item: dict[str, Any]) -> str:
        if item["kind"] == "factorized":
            return f"F{item['rank']}"
        return "D"

    qkv_short = "FUSED" if qkv["kind"] == "fused" else (
        "Q" + short(qkv["q"]) + "/K" + short(qkv["k"]) + "/V" + short(qkv["v"])
    )
    signature = f"QKV:{qkv_short} OUT:{short(out)} FC1:{short(fc1)} FC2:{short(fc2)}"

    projection_mib = qkv.get("mib", 0.0)
    if qkv["kind"] == "separate":
        projection_mib = sum(qkv[k]["mib"] for k in ("q", "k", "v"))
    projection_mib += out["mib"] + fc1["mib"] + fc2["mib"]

    return {
        "stored": stored + 1,
        "logical": logical_index(stored),
        "signature": signature,
        "projection_mib": round(projection_mib, 2),
        "qkv": qkv,
        "out": out,
        "fc1": fc1,
        "fc2": fc2,
    }


def read_timings(path: Path) -> dict[int, list[float]]:
    """Return per-stored-block durations from sequential progress JSONL events."""
    samples: dict[int, list[float]] = defaultdict(list)
    if not path.is_file():
        return samples

    previous: dict[int, tuple[int, float]] = {}
    with path.open("r", encoding="utf-8-sig") as stream:
        for raw_line in stream:
            try:
                event = json.loads(raw_line)
            except (json.JSONDecodeError, TypeError):
                continue
            if event.get("event") != "progress":
                continue
            step = event.get("step")
            block = event.get("block")
            elapsed = event.get("elapsed_s")
            if not isinstance(step, int) or not isinstance(block, int):
                continue
            if not isinstance(elapsed, (int, float)):
                continue

            prior = previous.get(step)
            if prior is not None and block == prior[0] + 1:
                delta = float(elapsed) - prior[1]
                if delta >= 0:
                    samples[block - 1].append(delta)
            previous[step] = (block, float(elapsed))
    return samples


def main() -> int:
    if not GGUF_PATH.is_file():
        raise FileNotFoundError(
            f"FL2VA GGUF not found at the canonical project path:\n{GGUF_PATH}"
        )

    reader = GGUFReader(str(GGUF_PATH), mode="r")
    tensors = {tensor.name: tensor for tensor in reader.tensors}
    indices = sorted({
        int(match.group(1))
        for name in tensors
        if (match := BLOCK_RE.match(name)) is not None
    })
    if indices != list(range(47)):
        raise RuntimeError(f"Expected stored blocks 0..46; found {len(indices)} blocks: {indices[:5]}...")

    layouts = [block_layout(tensors, index) for index in indices]
    timings = read_timings(TIMING_LOG)

    emit(
        "model",
        file=GGUF_PATH.name,
        stored_blocks=len(layouts),
        logical_blocks=LOGICAL_BLOCK_COUNT,
        dropped=list(DROPPED_LOGICAL_BLOCKS),
        timing_log=str(TIMING_LOG) if TIMING_LOG.is_file() else None,
        timing_samples=sum(len(v) for v in timings.values()),
    )

    grouped: dict[str, list[int]] = defaultdict(list)
    timed_groups: dict[str, list[float]] = defaultdict(list)
    for item in layouts:
        stored_zero = item["stored"] - 1
        values = timings.get(stored_zero, [])
        if values:
            item["median_s"] = round(statistics.median(values), 3)
            item["min_s"] = round(min(values), 3)
            item["max_s"] = round(max(values), 3)
            timed_groups[item["signature"]].append(statistics.median(values))
        else:
            item["median_s"] = None
        grouped[item["signature"]].append(item["stored"])
        emit(
            "block",
            stored=item["stored"],
            logical=item["logical"],
            layout=item["signature"],
            projection_mib=item["projection_mib"],
            median_s=item["median_s"],
            min_s=item.get("min_s"),
            max_s=item.get("max_s"),
        )

    for signature, blocks in grouped.items():
        values = timed_groups.get(signature, [])
        emit(
            "layout_group",
            layout=signature,
            blocks=blocks,
            median_block_s=round(statistics.median(values), 3) if values else None,
        )

    if timings:
        ranked = sorted(
            (
                (statistics.median(values), stored + 1, len(values))
                for stored, values in timings.items()
                if values
            ),
            reverse=True,
        )
        emit(
            "timing_extremes",
            slowest=[{"block": b, "median_s": round(t, 3), "samples": n} for t, b, n in ranked[:8]],
            fastest=[{"block": b, "median_s": round(t, 3), "samples": n} for t, b, n in ranked[-8:]],
        )
    else:
        emit(
            "timing_hint",
            message="For timing correlation, save the complete test.py JSONL output as test/h3_run.jsonl and rerun.",
        )

    del reader
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
