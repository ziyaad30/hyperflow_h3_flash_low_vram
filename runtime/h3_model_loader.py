"""Strict top-level MiniMax-H3 GGUF weight binding.

Tensor lookup is suffix-based to tolerate a GGUF namespace prefix, but every
suffix must resolve uniquely and every stored shape/type is validated.
"""
from __future__ import annotations

from dataclasses import dataclass
from types import SimpleNamespace
from typing import Any

import numpy as np
import torch

from engine.time_embedding import HyperFlowTimeWeights, TimestepMLPWeights
from engine.transformer_io import InputProjectionWeights, OutputProjectionWeights


@dataclass(frozen=True)
class H3TopLevelWeights:
    time: HyperFlowTimeWeights
    inputs: InputProjectionWeights
    outputs: OutputProjectionWeights


def _find(tensors: dict[str, Any], suffix: str) -> Any:
    matches = [name for name in tensors if name == suffix or name.endswith("." + suffix)]
    if len(matches) != 1:
        raise KeyError(f"expected one GGUF tensor ending in {suffix!r}, found {len(matches)}")
    return tensors[matches[0]]


def _load_aux(tensors: dict[str, Any], suffix: str, shape: tuple[int, ...],
              device: torch.device) -> torch.Tensor:
    tensor = _find(tensors, suffix)
    name = getattr(tensor.tensor_type, "name", str(tensor.tensor_type))
    raw = np.ascontiguousarray(tensor.data)
    count = int(np.prod(shape))
    if name == "BF16":
        if raw.dtype != np.uint8 or raw.nbytes != count * 2:
            raise ValueError(f"{suffix}: BF16 payload size mismatch")
        value = torch.from_numpy(raw.view("<u2").reshape(shape).copy()).view(torch.bfloat16)
    elif name == "F32":
        if raw.nbytes != count * 4:
            raise ValueError(f"{suffix}: F32 payload size mismatch")
        value = torch.from_numpy(raw.view("<f4").reshape(shape).copy())
    else:
        raise TypeError(f"{suffix}: expected BF16/F32 auxiliary tensor, found {name}")
    return value.to(device=device)


def _time_mlp(tensors: dict[str, Any], prefix: str, device: torch.device) -> TimestepMLPWeights:
    return TimestepMLPWeights(
        linear1_weight=_load_aux(tensors, prefix + ".proj_in.weight", (5376, 256), device),
        linear1_bias=_load_aux(tensors, prefix + ".proj_in.bias", (5376,), device),
        linear2_weight=_load_aux(tensors, prefix + ".proj_out.weight", (16, 5376), device),
        linear2_bias=_load_aux(tensors, prefix + ".proj_out.bias", (16,), device),
    )


def load_h3_top_level_weights(
    tensors: dict[str, Any],
    device: str | torch.device = "cuda",
) -> H3TopLevelWeights:
    """Load only top-level transformer embeddings/projections; block tensors stay streamed."""
    device = torch.device(device)
    time = HyperFlowTimeWeights(
        current=_time_mlp(tensors, "time_embedder", device),
        endpoint=_time_mlp(tensors, "endpoint_time_embedder", device),
    )
    inputs = InputProjectionWeights(
        video_weight=_load_aux(tensors, "video_patch_proj.weight", (5376, 96), device),
        video_bias=_load_aux(tensors, "video_patch_proj.bias", (5376,), device),
        audio_weight=_load_aux(tensors, "audio_patch_proj.weight", (5376, 32), device),
        audio_bias=_load_aux(tensors, "audio_patch_proj.bias", (5376,), device),
        context_weight=_load_aux(tensors, "condition_proj.weight", (5376, 5120), device),
        context_bias=_load_aux(tensors, "condition_proj.bias", (5376,), device),
    )
    outputs = OutputProjectionWeights(
        norm_weight=_load_aux(tensors, "final_layer.norm.weight", (5376,), device),
        norm_linear_weight=_load_aux(tensors, "final_layer.adaln_proj.linear.weight", (10752, 16), device),
        norm_linear_bias=_load_aux(tensors, "final_layer.adaln_proj.linear.bias", (10752,), device),
        video_weight=_load_aux(tensors, "final_layer.video_out.weight", (96, 5376), device),
        video_bias=_load_aux(tensors, "final_layer.video_out.bias", (96,), device),
        audio_weight=_load_aux(tensors, "final_layer.audio_out.weight", (32, 5376), device),
        audio_bias=_load_aux(tensors, "final_layer.audio_out.bias", (32,), device),
    )
    return H3TopLevelWeights(time, inputs, outputs)
