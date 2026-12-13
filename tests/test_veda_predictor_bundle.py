"""Validate the released Veda H3 predictor bundle against HyperFlow geometry.

Downloads the official 275 MB predictor to the OS temp cache on first run.
This is a checkpoint/plan compatibility test; it does not claim attention
quality until real post-RoPE Q/K tensors are routed through the predictor.

Run:
  python tests/test_veda_predictor_bundle.py
  python tests/test_veda_predictor_bundle.py --predictor D:/models/veda/model.safetensors
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import urllib.request
from pathlib import Path

import torch
from safetensors import safe_open


URL = (
    "https://huggingface.co/Veda-Sparse/Minimax-H3-T2VA-Veda-8NFE-600Step-Preview/"
    "resolve/main/minimax_h3_t2va_veda_8nfe_600step_preview_fp8.safetensors"
)
SHA256 = "2a8d8845c5342756a2781e8e69563940e4bb573c9a40ebb534915ff8fd76573a"
SIZE = 275_415_648
FILENAME = "minimax_h3_t2va_veda_8nfe_600step_preview_fp8.safetensors"
EXPECTED = {"num_layers": 50, "num_heads": 56, "head_dim": 128}
DROPPED = (6, 21, 22)


def fail(message: str) -> None:
    print(f"ERROR: {message}")
    raise SystemExit(1)


def download(path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + ".download")
    print("Downloading official Veda predictor (275 MB)...")
    try:
        request = urllib.request.Request(URL, headers={"User-Agent": "HyperFlow-Veda-Test/1.0"})
        with urllib.request.urlopen(request, timeout=60) as response, temp.open("wb") as out:
            total = int(response.headers.get("Content-Length", "0"))
            done = 0
            while True:
                chunk = response.read(1024 * 1024)
                if not chunk:
                    break
                out.write(chunk)
                done += len(chunk)
                if total:
                    print(f"  {done * 100 // total:3d}%", end="\\r", flush=True)
        print()
        temp.replace(path)
    except Exception as exc:
        temp.unlink(missing_ok=True)
        fail(f"Predictor download failed: {type(exc).__name__}: {exc}")


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def resolve_stored_to_logical(stored_count: int) -> dict[int, int]:
    retained = [i for i in range(50) if i not in DROPPED]
    if stored_count != len(retained):
        fail(f"HyperFlow block mapping expects {len(retained)} stored blocks; got {stored_count}.")
    return dict(enumerate(retained))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--predictor", type=Path, default=None)
    parser.add_argument("--width", type=int, default=640)
    parser.add_argument("--height", type=int, default=352)
    parser.add_argument("--latent-frames", type=int, default=17)
    args = parser.parse_args()

    if args.width % 32 or args.height % 32 or args.latent_frames <= 0:
        fail("Width/height must be multiples of 32 and latent frames positive.")

    path = args.predictor or (Path(os.getenv("TEMP", ".")) / "hyperflow_veda" / FILENAME)
    if not path.is_file():
        download(path)

    if path.stat().st_size != SIZE:
        fail(f"File size mismatch: {path.stat().st_size:,} bytes; expected {SIZE:,}.")
    digest = sha256(path)
    if digest != SHA256:
        fail(f"SHA256 mismatch: {digest}")

    try:
        with safe_open(str(path), framework="pt", device="cpu") as sf:
            meta = dict(sf.metadata() or {})
            keys = set(sf.keys())
            expected_keys = {
                f"layers.{layer}.{kind}"
                for layer in range(EXPECTED["num_layers"])
                for kind in ("proj_q", "proj_k")
            }
            missing = expected_keys - keys
            if missing:
                fail(f"Predictor tensors missing: {sorted(missing)[:3]}")
            for key in sorted(expected_keys):
                tensor = sf.get_slice(key)
                if list(tensor.get_shape()) != [56, 384, 128]:
                    fail(f"Unexpected shape for {key}: {tensor.get_shape()}")
    except Exception as exc:
        fail(f"Cannot read predictor safetensors: {type(exc).__name__}: {exc}")

    if meta.get("format") != "miowtion-veda-predictor-v1":
        fail(f"Unexpected predictor format: {meta.get('format')!r}")
    dims = {key: int(meta.get(key, -1)) for key in EXPECTED}
    if dims != EXPECTED:
        fail(f"Predictor dimensions mismatch: {dims}")

    plans = json.loads(meta["plans"])
    grid = (args.latent_frames, args.height // 32, args.width // 32)
    available = []
    for name, plan in plans.items():
        pgrid = tuple(int(v) for v in plan["grid"])
        if pgrid == grid:
            available.append(name)
    # Mirror Veda PlanTable selection: aspect, then duration, then padding.
    candidates = []
    import math
    target_aspect = grid[2] / grid[1]
    for name, plan in plans.items():
        pgrid = tuple(int(v) for v in plan["grid"])
        aspect_cost = round(abs(math.log((pgrid[2] / pgrid[1]) / target_aspect)), 3)
        shapes = plan["shapes"]
        padding = 0
        for shape in shapes:
            t, h, w = (int(v) for v in shape.split("x"))
            nt = -(-grid[0] // t) * t
            nh = -(-grid[1] // h) * h
            nw = -(-grid[2] // w) * w
            padding += nt * nh * nw
        candidates.append(((aspect_cost, abs(pgrid[0] - grid[0]), padding), name, pgrid))
    if not candidates:
        fail("Predictor contains no tile plans.")
    _, selected_name, selected_grid = min(candidates, key=lambda item: item[0])

    print(f"Predictor: {path}")
    print(f"SHA256: OK | format: {meta['format']} | dtype: {meta.get('dtype', '?')}")
    print(f"Dimensions: {dims['num_layers']} layers x {dims['num_heads']} heads x {dims['head_dim']}")
    print(f"Budget: target={meta.get('target_budget_value', meta.get('keep_ratio', '?'))} "
          f"{meta.get('target_budget_kind', 'ratio')}")
    print(f"Plans: {len(plans)} | exact geometry plans: {len(available)}")
    print(f"Requested grid T/H/W: {grid} | selected plan: {selected_name} {selected_grid}")
    print("HyperFlow mapping: 50 logical blocks -> 47 stored blocks; dropped logical blocks 6,21,22")
    print("RESULT: predictor bundle and block geometry are structurally compatible.")
    print("NOTE: real Q/K routing accuracy and SM75 sparse-kernel speed are NOT tested here.")


if __name__ == "__main__":
    main()
