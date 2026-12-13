"""Standalone HyperFlow H3 two-time sampling schedule.

The canonical 4/6/8-step sigma grids and modality shifts are transcribed from
Video-Rebirth/hyperflow-h3-flash (Apache-2.0), schedule.py. This module has no
Diffusers or upstream-runtime dependency.
"""
from __future__ import annotations

from collections.abc import Sequence

import torch

SIGMA_GRIDS: dict[int, tuple[float, ...]] = {
    4: (1.0, 0.681872, 0.205019, 0.036496, 0.0),
    6: (1.0, 0.825217, 0.471725, 0.147401, 0.049626, 0.015517, 0.0),
    8: (1.0, 0.931506, 0.839236, 0.703462, 0.5, 0.296538, 0.160764, 0.068494, 0.0),
}
DEFAULT_STEPS = 6
VIDEO_SHIFT = 12.0
AUDIO_SHIFT = 3.0


def sigma_grid(steps: int | None = None) -> tuple[float, ...]:
    """Return the official grid; custom grids can be passed directly to shift_sigmas."""
    steps = DEFAULT_STEPS if steps is None else int(steps)
    if steps <= 0:
        raise ValueError("num_inference_steps must be positive")
    if steps not in SIGMA_GRIDS:
        raise ValueError(
            f"no canonical HyperFlow H3 grid for {steps} steps; "
            f"official grids are {sorted(SIGMA_GRIDS)}"
        )
    return SIGMA_GRIDS[steps]


def shift_sigmas(sigmas: Sequence[float] | torch.Tensor, shift: float) -> torch.Tensor:
    """Apply MiniMax-H3's rational sigma shift in float32."""
    if shift <= 0:
        raise ValueError("sigma shift must be positive")
    grid = torch.as_tensor(sigmas, dtype=torch.float32).flatten().cpu()
    if grid.numel() < 2 or not bool(torch.isfinite(grid).all()):
        raise ValueError("sigma grid must contain at least two finite values")
    if bool(((grid < 0) | (grid > 1)).any()):
        raise ValueError("sigma values must be within [0,1]")
    return shift * grid / (1.0 + (shift - 1.0) * grid)


def build_row_time_pairs(
    *,
    video_indices: torch.Tensor,
    audio_indices: torch.Tensor,
    num_condition_video_rows: int,
    num_condition_audio_rows: int,
    num_text_tokens: int,
    video_time: tuple[float, float],
    audio_time: tuple[float, float],
    condition_video_timestep: float,
    condition_audio_timestep: float = 1.0,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Build unique per-row (t,r) pairs and the inverse packed-row index map.

    Generated video rows and text rows follow the video schedule. Generated
    audio rows follow the audio schedule. Conditioning video rows are pinned
    at the supplied noise-augmentation timestep (r=t); conditioning audio rows
    remain clean (t=r=1).
    """
    if num_condition_video_rows < 0 or num_condition_audio_rows < 0 or num_text_tokens < 0:
        raise ValueError("row counts cannot be negative")
    video_indices = video_indices.to(device="cpu", dtype=torch.long).flatten()
    audio_indices = audio_indices.to(device="cpu", dtype=torch.long).flatten()
    total = int(video_indices.numel() + audio_indices.numel() + num_text_tokens)
    if num_condition_video_rows > video_indices.numel() or num_condition_audio_rows > audio_indices.numel():
        raise ValueError("conditioning row count exceeds its modality row count")
    if video_indices.numel() and (int(video_indices.min()) < 0 or int(video_indices.max()) >= total):
        raise ValueError("video row index outside packed sequence")
    if audio_indices.numel() and (int(audio_indices.min()) < 0 or int(audio_indices.max()) >= total):
        raise ValueError("audio row index outside packed sequence")
    if torch.isin(video_indices, audio_indices).any():
        raise ValueError("video and audio row indices overlap")

    pairs = torch.tensor(video_time, dtype=torch.float32).repeat(total, 1)
    if num_condition_video_rows:
        pairs[video_indices[:num_condition_video_rows]] = float(condition_video_timestep)
    if num_condition_audio_rows:
        pairs[audio_indices[:num_condition_audio_rows]] = float(condition_audio_timestep)
    if audio_indices.numel() > num_condition_audio_rows:
        pairs[audio_indices[num_condition_audio_rows:]] = torch.tensor(audio_time, dtype=torch.float32)

    unique, inverse = torch.unique(pairs, dim=0, sorted=True, return_inverse=True)
    return unique[:, 0].contiguous(), unique[:, 1].contiguous(), inverse
