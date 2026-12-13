"""MiniMax-reference RoPE variant of the standalone H3 video VAE decoder.

Uses the same LightVAE-Lite checkpoint and HyperFlow's INT8/low-VRAM runtime.
The positional encoding follows the MiniMax-H3 decoder's native three-axis
(t, y, x) RoPE layout; tile scheduling, blending, temporal chunking, progress
and cancellation are shared with the existing HyperFlow decoder.
"""
from __future__ import annotations

import math

import torch
import torch.nn.functional as F

from runtime.h3_video_decoder import H3LightVAELiteVideoDecoder


def _minimax_token_ids(t: int, h: int, w: int, device: torch.device) -> torch.Tensor:
    """MiniMax-H3 cell-centre coordinates over temporal, vertical and horizontal axes."""
    axes = [
        (torch.arange(size, device=device, dtype=torch.float32) + 0.5) / size * 2.0 - 1.0
        for size in (t, h, w)
    ]
    return torch.stack(torch.meshgrid(*axes, indexing="ij"), dim=-1).reshape(1, t * h * w, 3)


def _minimax_rope_tables(ids: torch.Tensor, *, dim: int = 48, theta: float = 100.0):
    """Match the reference ViT decoder's split-half RoPE allocation across 3 axes."""
    axes = 3
    step = 2 * axes / dim
    exponents = torch.arange(0, 1, step, device=ids.device, dtype=torch.float32)
    inv = 1.0 / (theta ** exponents)
    angles = (2.0 * math.pi * ids.float().unsqueeze(-1) * inv).flatten(2, 3)
    cos = torch.cat((angles.cos(), angles.cos()), dim=-1).unsqueeze(2)
    sin = torch.cat((angles.sin(), angles.sin()), dim=-1).unsqueeze(2)
    return cos, sin


class H3MiniMaxStyleVideoDecoder(H3LightVAELiteVideoDecoder):
    """Same checkpoint/runtime as HyperFlow, with MiniMax-H3's native 3-axis RoPE."""

    backend_name = "minimax"

    def _prepare_tile(
        self,
        z: torch.Tensor,
        *,
        origin_y: int = 0,
        origin_x: int = 0,
        full_h: int | None = None,
        full_w: int | None = None,
    ):
        # The MiniMax-H3 reference decoder constructs RoPE over (T,H,W) and
        # decodes each spatial tile in its own local coordinate system.
        # Keep the inherited parameters for interface compatibility.
        del origin_y, origin_x, full_h, full_w
        batch, _, t, h, w = z.shape
        tokens = z.flatten(2).transpose(1, 2)
        hidden = F.linear(tokens, self.x_embedder_weight, self.x_embedder_bias)
        suffix = torch.cat(
            (self.register_tokens.expand(batch, -1, -1), torch.zeros_like(hidden[:, :1])),
            dim=1,
        )
        hidden = torch.cat((hidden, suffix), dim=1)

        ids = _minimax_token_ids(t, h, w, z.device)
        ids = torch.cat((ids, torch.zeros((1, 5, 3), device=z.device, dtype=ids.dtype)), dim=1)
        if ids.shape[1] != hidden.shape[1]:
            raise RuntimeError(
                f"MiniMax VAE RoPE/token length mismatch: {ids.shape[1]} != {hidden.shape[1]}"
            )
        cos, sin = _minimax_rope_tables(ids)
        return hidden, cos, sin, t, h, w
