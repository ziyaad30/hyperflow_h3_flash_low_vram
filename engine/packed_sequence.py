"""Packed multimodal sequence assembly for MiniMax-H3 HyperFlow.

The transformer consumes one unpadded sequence containing video, text and
audio rows. This module assembles already-projected modality rows into that
sequence and preserves the caller's explicit row ordering and RoPE positions.
"""
from __future__ import annotations

from dataclasses import dataclass

import torch


@dataclass(frozen=True)
class PackedSequence:
    hidden: torch.Tensor          # [sequence, hidden]
    token_tags: torch.Tensor      # [sequence], video=0, text=1, audio=2
    position_ids: torch.Tensor    # [sequence, 3]
    video_indices: torch.Tensor   # modality rows -> packed rows
    text_indices: torch.Tensor
    audio_indices: torch.Tensor


def _indices(value: torch.Tensor, name: str, length: int, device: torch.device) -> torch.Tensor:
    if value.ndim != 1:
        raise ValueError(f"{name} must be one-dimensional")
    result = value.to(device=device, dtype=torch.long)
    if result.numel() != length:
        raise ValueError(f"{name} length does not match its projected rows")
    return result


def assemble_packed_sequence(
    *,
    video_rows: torch.Tensor,
    text_rows: torch.Tensor,
    audio_rows: torch.Tensor,
    video_indices: torch.Tensor,
    text_indices: torch.Tensor,
    audio_indices: torch.Tensor,
    video_positions: torch.Tensor,
    text_positions: torch.Tensor,
    audio_positions: torch.Tensor,
    sequence_length: int | None = None,
) -> PackedSequence:
    """Scatter projected modality rows into a fully-covered packed sequence.

    Each positions tensor is in modality-row order and contains (t,h,w)
    coordinates. The three index arrays define the exact packed ordering.
    No implicit ordering, padding, or missing-row fill is performed.
    """
    rows = (video_rows, text_rows, audio_rows)
    if any(x.ndim != 2 for x in rows):
        raise ValueError("projected video/text/audio rows must each be rank two")
    hidden = int(video_rows.shape[-1])
    if hidden <= 0 or any(int(x.shape[-1]) != hidden for x in rows):
        raise ValueError("all modality rows must share the same non-empty hidden width")
    device = video_rows.device
    if any(x.device != device for x in rows):
        raise ValueError("all projected modality rows must be on the same device")
    if any(x.dtype != video_rows.dtype for x in rows):
        raise ValueError("all projected modality rows must share a dtype")

    vi = _indices(video_indices, "video_indices", video_rows.shape[0], device)
    ti = _indices(text_indices, "text_indices", text_rows.shape[0], device)
    ai = _indices(audio_indices, "audio_indices", audio_rows.shape[0], device)
    total = int(vi.numel() + ti.numel() + ai.numel())
    seq = total if sequence_length is None else int(sequence_length)
    if seq != total:
        raise ValueError("packed sequence must contain exactly all modality rows (no padding)")
    joined = torch.cat((vi, ti, ai))
    if joined.numel() and (int(joined.min()) < 0 or int(joined.max()) >= seq):
        raise ValueError("packed row index outside sequence bounds")
    if torch.unique(joined).numel() != seq:
        raise ValueError("modality indices must be disjoint and cover every packed row exactly once")

    def positions(value: torch.Tensor, name: str, count: int) -> torch.Tensor:
        if value.shape != (count, 3):
            raise ValueError(f"{name} must have shape [{count},3]")
        if not torch.isfinite(value).all():
            raise ValueError(f"{name} must contain finite coordinates")
        return value.to(device=device, dtype=torch.float64)

    vp = positions(video_positions, "video_positions", vi.numel())
    tp = positions(text_positions, "text_positions", ti.numel())
    ap = positions(audio_positions, "audio_positions", ai.numel())

    packed = torch.empty((seq, hidden), device=device, dtype=video_rows.dtype)
    packed = packed.index_copy(0, vi, video_rows)
    packed = packed.index_copy(0, ti, text_rows)
    packed = packed.index_copy(0, ai, audio_rows)

    tags = torch.empty((seq,), device=device, dtype=torch.long)
    tags = tags.index_fill(0, vi, 0)
    tags = tags.index_fill(0, ti, 1)
    tags = tags.index_fill(0, ai, 2)

    pos = torch.empty((seq, 3), device=device, dtype=torch.float64)
    pos = pos.index_copy(0, vi, vp)
    pos = pos.index_copy(0, ti, tp)
    pos = pos.index_copy(0, ai, ap)
    return PackedSequence(packed, tags, pos, vi, ti, ai)


def split_packed_outputs(
    video_output_rows: torch.Tensor,
    audio_output_rows: torch.Tensor,
    video_indices: torch.Tensor,
    audio_indices: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Select modality velocities from packed final hidden rows in source row order."""
    if video_output_rows.ndim != 2 or audio_output_rows.ndim != 2:
        raise ValueError("output heads must return rank-two packed-row tensors")
    if video_output_rows.shape[0] != audio_output_rows.shape[0]:
        raise ValueError("video and audio output heads must process the same packed sequence")
    device = video_output_rows.device
    if audio_output_rows.device != device:
        raise ValueError("video and audio output heads must share a device")
    vi = video_indices.to(device=device, dtype=torch.long).flatten()
    ai = audio_indices.to(device=device, dtype=torch.long).flatten()
    for name, idx in (("video_indices", vi), ("audio_indices", ai)):
        if idx.numel() and (int(idx.min()) < 0 or int(idx.max()) >= video_output_rows.shape[0]):
            raise ValueError(f"{name} outside packed output bounds")
    return video_output_rows.index_select(0, vi), audio_output_rows.index_select(0, ai)
