"""Standalone MiniMax-H3 modality input and output projection math."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

import torch
import torch.nn.functional as F


@dataclass(frozen=True)
class InputProjectionWeights:
    video_weight: torch.Tensor       # [5376, 96]
    video_bias: torch.Tensor         # [5376]
    audio_weight: torch.Tensor       # [5376, 32]
    audio_bias: torch.Tensor         # [5376]
    context_weight: torch.Tensor     # [5376, 5120]
    context_bias: torch.Tensor       # [5376]


@dataclass(frozen=True)
class OutputProjectionWeights:
    norm_weight: torch.Tensor        # [5376]
    norm_linear_weight: torch.Tensor # [10752, 16]
    norm_linear_bias: torch.Tensor   # [10752]
    video_weight: torch.Tensor      # [96, 5376]
    video_bias: torch.Tensor         # [96]
    audio_weight: torch.Tensor      # [32, 5376]
    audio_bias: torch.Tensor         # [32]


def _linear(x: torch.Tensor, weight: torch.Tensor, bias: torch.Tensor) -> torch.Tensor:
    if weight.ndim != 2 or x.shape[-1] != weight.shape[-1]:
        raise ValueError("linear input/weight dimensions do not match")
    if bias.shape != (weight.shape[0],):
        raise ValueError("linear bias dimension does not match output width")
    return F.linear(x.to(weight.dtype), weight, bias)


def project_modality_inputs(
    video_patches: torch.Tensor,
    audio_latents: torch.Tensor,
    text_condition: torch.Tensor,
    weights: InputProjectionWeights,
    *,
    refine_text: Callable[[torch.Tensor], torch.Tensor] | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Project patchified video, audio latent rows and Qwen text rows to hidden width 5376.

    Video patch rows have 96 features (24 channels × 1×2×2 patch); audio rows
    have 32 features; text context rows have 5120 features. The optional
    refiner callback is applied after context projection, matching model order.
    """
    if video_patches.ndim != 2 or video_patches.shape[-1] != 96:
        raise ValueError("video_patches must be [video_rows,96]")
    if audio_latents.ndim != 2 or audio_latents.shape[-1] != 32:
        raise ValueError("audio_latents must be [audio_rows,32]")
    if text_condition.ndim != 2 or text_condition.shape[-1] != 5120:
        raise ValueError("text_condition must be [text_rows,5120]")
    device = video_patches.device
    if audio_latents.device != device or text_condition.device != device:
        raise ValueError("video/audio/text inputs must share a device")

    video = _linear(video_patches, weights.video_weight, weights.video_bias)
    audio = _linear(audio_latents, weights.audio_weight, weights.audio_bias)
    text = _linear(text_condition, weights.context_weight, weights.context_bias)
    if refine_text is not None:
        text = refine_text(text)
        if text.shape != (text_condition.shape[0], 5376):
            raise ValueError("text refiner must preserve [text_rows,5376]")
    # H3's text projection/refiner defines the packed-stream dtype (BF16 in
    # the released mixed-precision checkpoint); video/audio patch projections
    # are FP32 and are explicitly cast before scatter.
    video = video.to(dtype=text.dtype)
    audio = audio.to(dtype=text.dtype)
    return video, audio, text


def final_norm_and_output_heads(
    packed_hidden: torch.Tensor,
    temb: torch.Tensor,
    timestep_indices: torch.Tensor,
    weights: OutputProjectionWeights,
    *,
    eps: float = 1e-5,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Apply timestep-conditioned final RMSNorm and both modality heads.

    Both heads are evaluated over the packed sequence; callers select their
    video/audio rows using the packed modality indices.
    """
    if packed_hidden.ndim != 2 or packed_hidden.shape[-1] != 5376:
        raise ValueError("packed_hidden must be [sequence,5376]")
    if temb.ndim != 2 or temb.shape[-1] != 16:
        raise ValueError("temb must be [time_pairs,16]")
    indices = timestep_indices.to(device=packed_hidden.device, dtype=torch.long).flatten()
    if indices.shape != (packed_hidden.shape[0],):
        raise ValueError("timestep_indices must contain one index per packed row")
    if indices.numel() and (int(indices.min()) < 0 or int(indices.max()) >= temb.shape[0]):
        raise ValueError("timestep_indices outside timestep embedding table")

    mod = _linear(F.silu(temb), weights.norm_linear_weight, weights.norm_linear_bias)
    shift, scale = mod.chunk(2, dim=-1)
    x = packed_hidden.float()
    norm = x * torch.rsqrt(x.square().mean(dim=-1, keepdim=True) + eps)
    norm = norm.to(packed_hidden.dtype) * weights.norm_weight.to(packed_hidden.dtype)
    norm = norm * (1.0 + scale.index_select(0, indices).to(norm.dtype))
    norm = norm + shift.index_select(0, indices).to(norm.dtype)

    video = _linear(norm, weights.video_weight, weights.video_bias)
    audio = _linear(norm, weights.audio_weight, weights.audio_bias)
    if video.shape != (packed_hidden.shape[0], 96):
        raise ValueError("video output head must return [sequence,96]")
    if audio.shape != (packed_hidden.shape[0], 32):
        raise ValueError("audio output head must return [sequence,32]")
    return video, audio
