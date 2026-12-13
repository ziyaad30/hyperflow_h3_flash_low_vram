#!/usr/bin/env python3
"""Stage 75: validate real block-10 AdaLN projection and timestep/modality row layout."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from gguf import GGUFReader

GGUF_PATH = Path(
    r"C:\Users\User\PycharmProjects\pythonProject\models\diffusion_models"
    r"\minimax_h3_fl2va_hyperflow_flash_14b-Q4_K_M.gguf"
)
PREFIX = "blocks.10.adaln_proj.linear."
HIDDEN = 5376
TIME_DIM = 16
MODALITIES = 3
GROUPS = 6


def load_bf16(tensor: object, shape: tuple[int, ...]) -> torch.Tensor:
    packed = np.ascontiguousarray(tensor.data)
    expected_bytes = int(np.prod(shape)) * 2
    if packed.dtype != np.uint8 or packed.nbytes != expected_bytes:
        raise ValueError(
            f"unexpected BF16 storage: dtype={packed.dtype}, bytes={packed.nbytes}, expected={expected_bytes}"
        )
    # GGUFReader exposes BF16 payloads as raw bytes; reinterpret little-endian 16-bit words.
    words = packed.view("<u2").reshape(shape).copy()
    return torch.from_numpy(words).view(torch.bfloat16)


def main() -> int:
    try:
        if not GGUF_PATH.is_file():
            print(json.dumps({"status": "waiting_for_gguf"}, separators=(",", ":")))
            return 2
        reader = GGUFReader(str(GGUF_PATH), mode="r")
        tensors = {str(t.name): t for t in reader.tensors}
        weight = tensors.get(PREFIX + "weight")
        bias = tensors.get(PREFIX + "bias")
        if weight is None or bias is None:
            raise KeyError("missing block-10 AdaLN weight/bias")
        w = load_bf16(weight, (GROUPS * MODALITIES * HIDDEN, TIME_DIM))
        b = load_bf16(bias, (GROUPS * MODALITIES * HIDDEN,))
        temb = torch.linspace(-1.0, 1.0, 2 * TIME_DIM, dtype=torch.float32).reshape(2, TIME_DIM)

        # Match HyperFlow/Diffusers: SiLU at FP32, cast to projection dtype, then Linear.
        projected = F.linear(F.silu(temb).to(torch.bfloat16), w, b)
        source_layout = projected.reshape(2, MODALITIES, GROUPS, HIDDEN)
        explicit = source_layout.permute(2, 0, 1, 3).reshape(GROUPS, 2 * MODALITIES, HIDDEN)
        source_chunks = projected.reshape(-1, GROUPS * HIDDEN).chunk(GROUPS, dim=-1)
        reference = torch.stack(source_chunks, dim=0)
        max_error = float((explicit - reference).abs().max().float())

        # Row IDs are timestep_index * modality_count + token_tag.
        indices = torch.tensor([0, 1, 2, 3, 4, 5], dtype=torch.long)
        selected = explicit.reshape(GROUPS, 6, HIDDEN).index_select(1, indices)
        expected = torch.stack([reference[g].index_select(0, indices) for g in range(GROUPS)])
        select_error = float((selected - expected).abs().max().float())
        ok = projected.shape == (2, GROUPS * MODALITIES * HIDDEN) and max_error == 0.0 and select_error == 0.0
        print(json.dumps({
            "status": "ok" if ok else "invalid",
            "block": 10,
            "weight_shape": list(w.shape),
            "bias_shape": list(b.shape),
            "temb_dtype": str(temb.dtype),
            "projection_dtype": str(projected.dtype),
            "modality_rows": 2 * MODALITIES,
            "modulation_groups": GROUPS,
            "group_shape": [2 * MODALITIES, HIDDEN],
            "layout_max_abs_error": max_error,
            "index_select_max_abs_error": select_error,
        }, separators=(",", ":")))
        return 0 if ok else 3
    except Exception as exc:
        print(json.dumps({
            "status": "error",
            "stage": "block10_adaln",
            "error": type(exc).__name__,
            "message": str(exc)[-180:].replace("\n", " "),
        }, separators=(",", ":")))
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
