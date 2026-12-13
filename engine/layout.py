"""MiniMax-H3 video patchification and exact packed rotary/layout geometry."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch

ROPE_FRAME_RESCALE = 5.0 / 3.0
ROPE_FRAMES_PER_LATENT = (1, 4, 4, 4, 4)
ROPE_SPATIAL_SCALE = 32.0


@dataclass(frozen=True)
class H3PackedLayout:
    position_ids: torch.Tensor
    token_tags: torch.Tensor
    video_indices: torch.Tensor
    audio_indices: torch.Tensor
    text_indices: torch.Tensor
    num_condition_video_rows: int
    num_condition_audio_rows: int

    @property
    def sequence_length(self) -> int:
        return int(self.position_ids.shape[0])


def patchify_video_latents(
    latents: torch.Tensor,
    patch_size: tuple[int, int, int] = (1, 2, 2),
) -> torch.Tensor:
    """Pack [B,C,T,H,W] latents into frame-major, row-major patch rows."""
    if latents.ndim != 5:
        raise ValueError("video latents must have shape [batch,channels,frames,height,width]")
    pt, ph, pw = (int(v) for v in patch_size)
    if min(pt, ph, pw) <= 0:
        raise ValueError("patch dimensions must be positive")
    batch, channels, frames, height, width = latents.shape
    if frames % pt or height % ph or width % pw:
        raise ValueError("video latent dimensions must be divisible by patch_size")
    x = latents.reshape(batch, channels, frames // pt, pt,
                        height // ph, ph, width // pw, pw)
    x = x.permute(0, 2, 4, 6, 1, 3, 5, 7)
    return x.reshape(-1, channels * pt * ph * pw).contiguous()


def _spatial_axis(dim: int, patch: int, sqrt_area: float) -> torch.Tensor:
    ratio = dim / sqrt_area
    left = (1.0 - ratio) / 2.0
    grid = np.linspace(left, left + ratio, dim // patch, endpoint=False) * ROPE_SPATIAL_SCALE
    return torch.from_numpy(grid).to(torch.float64)


def _frame_grid(height: int, width: int, patch_h: int, patch_w: int):
    sqrt_area = np.sqrt(height * width)
    h = _spatial_axis(height, patch_h, sqrt_area)
    w = _spatial_axis(width, patch_w, sqrt_area)
    grids = torch.meshgrid(h, w, indexing="ij")
    return torch.stack([g.reshape(-1) for g in grids], dim=-1), w


def _temporal_grid(count: int, origin: float) -> torch.Tensor:
    spans = torch.tensor(
        [ROPE_FRAME_RESCALE * ROPE_FRAMES_PER_LATENT[i % len(ROPE_FRAMES_PER_LATENT)]
         for i in range(count)], dtype=torch.float64
    )
    return origin + torch.cat((torch.zeros(1, dtype=torch.float64), spans[:-1].cumsum(0)))


def build_h3_packed_layout(
    *,
    text_token_tags: torch.Tensor,
    num_latent_frames: int,
    latent_height: int,
    latent_width: int,
    num_audio_latents: int,
    audio_channels: int = 2,
    patch_size: tuple[int, int, int] = (1, 2, 2),
    audio_tag: int = 2,
    video_tag: int = 0,
    keyframe_anchors: tuple[str, ...] = (),
) -> H3PackedLayout:
    """Build the official [text | keyframe conditions | target audio | target video] row layout."""
    pt, ph, pw = (int(v) for v in patch_size)
    if pt != 1:
        raise ValueError("the released MiniMax-H3 video patch temporal size is 1")
    if min(ph, pw, audio_channels) <= 0 or min(num_latent_frames, latent_height, latent_width, num_audio_latents) <= 0:
        raise ValueError("latent geometry and audio channel count must be positive")
    if latent_height % ph or latent_width % pw:
        raise ValueError("latent spatial dimensions must be divisible by patch size")
    if text_token_tags.ndim != 1:
        raise ValueError("text_token_tags must be a one-dimensional tag vector")
    if any(anchor not in ("first", "last") for anchor in keyframe_anchors):
        raise ValueError("keyframe anchors must be 'first' or 'last'")

    rows_per_frame = (latent_height // ph) * (latent_width // pw)
    text_count = int(text_token_tags.numel())
    condition_rows = len(keyframe_anchors) * rows_per_frame
    audio_rows = num_audio_latents * audio_channels
    video_rows = num_latent_frames * rows_per_frame
    sequence = text_count + condition_rows + audio_rows + video_rows
    condition_start = text_count
    audio_start = condition_start + condition_rows
    video_start = audio_start + audio_rows

    positions = torch.zeros((sequence, 3), dtype=torch.float64)
    positions[:text_count, 0] = torch.arange(text_count, dtype=torch.float64)
    frame_grid, width_grid = _frame_grid(latent_height, latent_width, ph, pw)

    if keyframe_anchors:
        spans = np.ones(num_latent_frames, dtype=np.float64) * ROPE_FRAME_RESCALE
        for offset, multiplier in enumerate(ROPE_FRAMES_PER_LATENT):
            spans[offset::len(ROPE_FRAMES_PER_LATENT)] *= multiplier
        for i, anchor in enumerate(keyframe_anchors):
            anchor_time = float(text_count) if anchor == "first" else (
                float(text_count) + float(spans.sum()) - ROPE_FRAME_RESCALE
            )
            start = condition_start + i * rows_per_frame
            end = start + rows_per_frame
            positions[start:end, 0] = anchor_time
            positions[start:end, 1:] = frame_grid

    audio_time = float(text_count) + torch.arange(num_audio_latents, dtype=torch.float64)
    positions[audio_start:video_start, 0] = audio_time.repeat(audio_channels)
    positions[audio_start:video_start, 2] = torch.cat((
        torch.full((num_audio_latents,), float(width_grid[0]), dtype=torch.float64),
        torch.full((audio_rows - num_audio_latents,), float(width_grid[-1]), dtype=torch.float64),
    ))

    video_positions = torch.empty((num_latent_frames, rows_per_frame, 3), dtype=torch.float64)
    video_positions[:, :, 0] = _temporal_grid(num_latent_frames, float(text_count))[:, None]
    video_positions[:, :, 1:] = frame_grid[None]
    positions[video_start:] = video_positions.reshape(-1, 3)

    video_indices = torch.cat((
        torch.arange(condition_start, audio_start),
        torch.arange(video_start, sequence),
    )).long()
    audio_indices = torch.arange(audio_start, video_start).long()
    text_indices = torch.arange(text_count).long()

    tags = torch.empty(sequence, dtype=torch.long)
    tags[text_indices] = text_token_tags.to(torch.long)
    tags[audio_indices] = int(audio_tag)
    tags[video_indices] = int(video_tag)
    return H3PackedLayout(
        positions, tags, video_indices, audio_indices, text_indices,
        condition_rows, 0,
    )


def unpatchify_video_latents(
    rows: torch.Tensor,
    *,
    num_latent_frames: int,
    latent_height: int,
    latent_width: int,
    channels: int = 24,
    patch_size: tuple[int, int, int] = (1, 2, 2),
) -> torch.Tensor:
    """Invert patchify_video_latents for one generated video batch."""
    if rows.ndim != 2:
        raise ValueError("video rows must be [num_patches,patch_features]")
    pt, ph, pw = (int(v) for v in patch_size)
    if pt != 1 or min(ph, pw, channels) <= 0:
        raise ValueError("invalid H3 patch geometry")
    if num_latent_frames % pt or latent_height % ph or latent_width % pw:
        raise ValueError("latent dimensions must be divisible by patch_size")
    expected = channels * pt * ph * pw
    if rows.shape[1] != expected:
        raise ValueError(f"patch feature width must be {expected}")
    patches_per_frame = (latent_height // ph) * (latent_width // pw)
    expected_rows = num_latent_frames * patches_per_frame
    if rows.shape[0] != expected_rows:
        raise ValueError(f"expected {expected_rows} video rows, received {rows.shape[0]}")
    x = rows.reshape(
        1, num_latent_frames // pt, latent_height // ph, latent_width // pw,
        channels, pt, ph, pw,
    )
    x = x.permute(0, 4, 1, 5, 2, 6, 3, 7)
    return x.reshape(1, channels, num_latent_frames, latent_height, latent_width).contiguous()
