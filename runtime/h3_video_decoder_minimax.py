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

    def _decode_spatial_tiled(
        self,
        f,
        z: torch.Tensor,
        on_layer=None,
        should_abort=None,
    ) -> torch.Tensor:
        """Decode one spatial tile at a time, following MiniMax-H3's tiled_canvas walk."""
        _, _, _, latent_h, latent_w = z.shape
        pixel_h, pixel_w = latent_h * self.vae_ratio, latent_w * self.vae_ratio
        y_idx, y_len, y_overlap = self._split_tiles(pixel_h)
        x_idx, x_len, x_overlap = self._split_tiles(pixel_w)

        canvas = None
        strip = None
        out_y = 0
        tile_count = len(y_idx) * len(x_idx)
        tile_number = 0

        for i, (y0, tile_height_px) in enumerate(zip(y_idx, y_len)):
            new_strip = None
            left_tail = None
            out_x = 0
            decoded_row_height = 0

            for j, (x0, tile_width_px) in enumerate(zip(x_idx, x_len)):
                if should_abort is not None and should_abort():
                    raise InterruptedError("H3 video VAE decode cancelled")
                tile_number += 1
                y1 = y0 + tile_height_px
                x1 = x0 + tile_width_px
                tile_latent = z[
                    ..., y0 // self.vae_ratio:y1 // self.vae_ratio,
                    x0 // self.vae_ratio:x1 // self.vae_ratio
                ]
                # MiniMax's reference decoder streams each tile through the
                # block stack independently instead of keeping every tile's
                # token sequence resident on CUDA at once.
                tile_callback = on_layer if tile_number == tile_count else None
                tile = self._decode_tile_group(
                    f,
                    [(tile_latent, 0, 0)],
                    latent_h,
                    latent_w,
                    tile_callback,
                    should_abort,
                )[0]
                del tile_latent

                if i > 0:
                    reference = strip[..., :, x0:x1]
                    tile = self._blend(reference, tile, y_overlap[i - 1], dim=-2)
                if j > 0:
                    tile = self._blend(left_tail, tile, x_overlap[j - 1], dim=-1)

                last_x = j == len(x_idx) - 1
                left_tail = None if last_x else tile[..., :, -x_overlap[j]:].clone()
                if not last_x:
                    tile = tile[..., :, :-x_overlap[j]]

                last_y = i == len(y_idx) - 1
                if not last_y:
                    if new_strip is None:
                        new_strip = torch.empty(
                            (*tile.shape[:-2], y_overlap[i], pixel_w),
                            dtype=tile.dtype,
                            device=tile.device,
                        )
                    new_strip[..., :, out_x:out_x + tile.shape[-1]] = tile[..., -y_overlap[i]:, :]
                    tile = tile[..., :-y_overlap[i], :]

                if canvas is None:
                    canvas = torch.empty(
                        (*tile.shape[:-2], pixel_h, pixel_w),
                        dtype=torch.float32,
                        device="cpu",
                    )
                canvas[..., out_y:out_y + tile.shape[-2], out_x:out_x + tile.shape[-1]].copy_(tile)
                decoded_row_height = tile.shape[-2]
                out_x += tile.shape[-1]
                del tile

            strip = new_strip
            out_y += decoded_row_height

        if canvas is None or out_y != pixel_h:
            raise RuntimeError(
                f"MiniMax-style tile assembly produced height {out_y}; expected {pixel_h}"
            )
        return canvas
