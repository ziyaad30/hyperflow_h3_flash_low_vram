"""Standalone single-frame LightVAE-Lite spatial encoder for FL2VA keyframes."""
from __future__ import annotations

import gc
from collections.abc import Callable
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from safetensors import safe_open

from runtime.h3_vae_stats import LATENTS_MEAN, LATENTS_STD, PIXEL_MEAN, PIXEL_STD


class H3LightVAELiteVideoEncoder:
    """Encode one RGB keyframe into normalized [1,24,1,H/16,W/16] conditioning latents."""

    _CH = 128
    _CH_MULT = (1, 2, 2, 4, 4, 8)
    _SPACE_DOWN = (2, 2, 2, 2, 1, 1)
    _TIME_DOWN = (1, 2, 2, 1, 1, 1)
    _NUM_RES_BLOCKS = 2
    _ENCODE_SEED = 42

    def __init__(
        self,
        checkpoint_path: str | Path,
        *,
        device: str | torch.device = "cuda",
        tile_size: int = 256,
        tile_overlap_min: int = 64,
        encode_seed: int = 42,
    ):
        self.path = str(checkpoint_path)
        self.device = torch.device(device)
        self.tile_size = int(tile_size)
        self.tile_overlap_min = int(tile_overlap_min)
        self.encode_seed = int(encode_seed)
        if self.tile_size <= 0 or self.tile_overlap_min < 0 or self.tile_size % 16 or self.tile_overlap_min % 16:
            raise ValueError("invalid VAE encoder tile geometry")
        self.weights: dict[str, torch.Tensor] = {}
        with safe_open(self.path, framework="pt", device="cpu") as f:
            for key in f.keys():
                if key.startswith("encoder.") or key.startswith("quant_conv."):
                    value = f.get_tensor(key)
                    if value.dtype not in (torch.float16, torch.bfloat16, torch.float32):
                        raise TypeError(f"unsupported LightVAE-Lite encoder tensor dtype for {key}: {value.dtype}")
                    self.weights[key] = value.to(device=self.device, dtype=torch.float32)
        required = (
            "encoder.conv_in.weight", "encoder.conv_in.bias",
            "encoder.norm_out.weight", "encoder.norm_out.bias",
            "encoder.conv_out.weight", "encoder.conv_out.bias",
            "quant_conv.weight", "quant_conv.bias",
        )
        missing = [key for key in required if key not in self.weights]
        if missing:
            raise KeyError("LightVAE-Lite checkpoint is missing encoder tensors: " + ", ".join(missing[:6]))
        self._block_mid = [self._CH * mult for mult in self._CH_MULT]
        self._block_in = [self._block_mid[0]] + self._block_mid[:-1]
        self._block_out = list(self._block_mid)
        if self.weights["encoder.conv_in.weight"].shape[0] != self._block_in[0]:
            raise ValueError("unexpected LightVAE-Lite encoder input width")
        if self.weights["quant_conv.weight"].shape[0] != 48:
            raise ValueError("LightVAE-Lite quant_conv must return 48 posterior channels")

    def _weight(self, name: str) -> torch.Tensor:
        try:
            return self.weights[name]
        except KeyError as exc:
            raise KeyError(f"LightVAE-Lite encoder tensor not found: {name}") from exc

    def _conv(
        self,
        x: torch.Tensor,
        prefix: str,
        *,
        stride: int = 1,
        pad: tuple[int, int, int, int] = (0, 0, 0, 0),
    ) -> torch.Tensor:
        weight = self._weight(prefix + ".weight")
        if weight.ndim == 5:
            # CausalConv3d with a one-frame input has no past frames: only the current (last) temporal tap remains.
            weight = weight[:, :, -1]
        elif weight.ndim != 4:
            raise ValueError(f"{prefix}: expected Conv3d/Conv2d weight, got {tuple(weight.shape)}")
        bias = self.weights.get(prefix + ".bias")
        if any(pad):
            x = F.pad(x, pad, mode="reflect")
        return F.conv2d(x, weight, bias, stride=stride)

    def _group_norm(self, x: torch.Tensor, prefix: str) -> torch.Tensor:
        return F.group_norm(
            x,
            num_groups=32,
            weight=self._weight(prefix + ".weight"),
            bias=self._weight(prefix + ".bias"),
            eps=1e-6,
        )

    def _resnet_block(
        self,
        x: torch.Tensor,
        prefix: str,
        in_channels: int,
        out_channels: int,
    ) -> torch.Tensor:
        if prefix + ".norm1.weight" not in self.weights:
            if in_channels == out_channels:
                return x
            return self._conv(x, prefix + ".nin_shortcut")

        residual = x
        h = F.silu(self._group_norm(x, prefix + ".norm1"))
        h = self._conv(h, prefix + ".conv1", pad=(1, 1, 1, 1))
        if in_channels != out_channels:
            residual = self._conv(x, prefix + ".nin_shortcut")
        h = F.silu(self._group_norm(h, prefix + ".norm2"))
        h = self._conv(h, prefix + ".conv2", pad=(1, 1, 1, 1))
        return h + residual

    def _encode_tile(
        self,
        pixels: torch.Tensor,
        on_progress: Callable[[int, int], None] | None = None,
        should_abort: Callable[[], bool] | None = None,
    ) -> torch.Tensor:
        x = pixels.to(device=self.device, dtype=torch.float32)
        h = self._conv(x, "encoder.conv_in", pad=(1, 1, 1, 1))
        for level, (mid, in_ch) in enumerate(zip(self._block_mid, self._block_in)):
            for block in range(self._NUM_RES_BLOCKS):
                if should_abort is not None and should_abort():
                    raise InterruptedError("H3 keyframe VAE encoding cancelled")
                block_in = in_ch if block == 0 else mid
                h = self._resnet_block(
                    h, f"encoder.down.{level}.block.{block}", block_in, mid
                )
                if on_progress is not None:
                    on_progress(level + 1, block + 1)
            if self._SPACE_DOWN[level] * self._TIME_DOWN[level] > 1:
                h = self._conv(
                    h,
                    f"encoder.down.{level}.downsample.conv",
                    stride=self._SPACE_DOWN[level],
                    pad=(0, 1, 0, 1),
                )
        h = F.silu(self._group_norm(h, "encoder.norm_out"))
        h = self._conv(h, "encoder.conv_out", pad=(1, 1, 1, 1))
        h = self._conv(h, "quant_conv")
        return h.unsqueeze(2).cpu()

    def _split_tiles(self, input_len: int):
        if self.tile_size >= input_len:
            return [0], [input_len], []
        count = int(np.ceil(input_len / self.tile_size))
        while True:
            overlaps = [self.tile_overlap_min] * (count - 1)
            remaining = self.tile_size * count - sum(overlaps) - input_len
            if remaining >= 0:
                break
            count += 1
        remaining_units = remaining // 16
        for index in range(remaining_units):
            overlaps[index % (count - 1)] += 16
        starts = [0]
        for index in range(count - 1):
            starts.append(starts[-1] + self.tile_size - overlaps[index])
        return starts, [self.tile_size] * count, overlaps

    @staticmethod
    def _blend(a: torch.Tensor, b: torch.Tensor, extent: int, dim: int) -> torch.Tensor:
        extent = min(a.shape[dim], b.shape[dim], extent)
        if extent <= 0:
            return b
        positions = torch.arange(extent, device=b.device, dtype=b.dtype)
        wa, wb = 1 - positions / extent, positions / extent
        shape = [1] * a.ndim
        shape[dim] = extent
        wa, wb = wa.view(shape), wb.view(shape)
        sa, sb = [slice(None)] * a.ndim, [slice(None)] * b.ndim
        sa[dim], sb[dim] = slice(-extent, None), slice(0, extent)
        blended = a[tuple(sa)] * wa + b[tuple(sb)] * wb
        if extent < b.shape[dim]:
            rest = [slice(None)] * b.ndim
            rest[dim] = slice(extent, None)
            return torch.cat((blended, b[tuple(rest)]), dim=dim)
        return blended

    def _tiled_encode_moments(
        self,
        pixels: torch.Tensor,
        on_progress: Callable[[int, int, int], None] | None,
        should_abort: Callable[[], bool] | None,
    ) -> torch.Tensor:
        height, width = pixels.shape[-2:]
        y_idx, y_len, y_overlap = self._split_tiles(height)
        x_idx, x_len, x_overlap = self._split_tiles(width)
        rows = []
        total_tiles = len(y_idx) * len(x_idx)
        tile_number = 0
        for y0, yh in zip(y_idx, y_len):
            row = []
            for x0, xw in zip(x_idx, x_len):
                if should_abort is not None and should_abort():
                    raise InterruptedError("H3 keyframe VAE encoding cancelled")
                tile = pixels[..., y0:y0 + yh, x0:x0 + xw]
                tile_progress = None if on_progress is None else (
                    lambda level, block, tile_id=tile_number: on_progress(tile_id + 1, level, block)
                )
                row.append(self._encode_tile(tile, tile_progress, should_abort))
                tile_number += 1
            rows.append(row)

        latent_y_overlap = [value // 16 for value in y_overlap]
        latent_x_overlap = [value // 16 for value in x_overlap]
        result_rows = []
        for i, row in enumerate(rows):
            result_row = []
            for j, tile in enumerate(row):
                if i > 0:
                    tile = self._blend(rows[i - 1][j], tile, latent_y_overlap[i - 1], dim=-2)
                if j > 0:
                    tile = self._blend(row[j - 1], tile, latent_x_overlap[j - 1], dim=-1)
                if i < len(rows) - 1 and latent_y_overlap[i] > 0:
                    tile = tile[..., :-latent_y_overlap[i], :]
                if j < len(row) - 1 and latent_x_overlap[j] > 0:
                    tile = tile[..., :, :-latent_x_overlap[j]]
                result_row.append(tile)
            result_rows.append(torch.cat(result_row, dim=-1))
        return torch.cat(result_rows, dim=-2)

    @torch.no_grad()
    def encode_condition(
        self,
        image,
        *,
        on_progress: Callable[[int, int, int], None] | None = None,
        should_abort: Callable[[], bool] | None = None,
    ) -> torch.Tensor:
        """Return one normalized [1,24,1,H/16,W/16] keyframe latent on CPU."""
        if hasattr(image, "convert"):
            image = image.convert("RGB")
        pixels = np.asarray(image)
        if pixels.ndim != 3 or pixels.shape[-1] != 3:
            raise ValueError("keyframe image must be RGB [height,width,3]")
        if pixels.dtype != np.uint8:
            if np.issubdtype(pixels.dtype, np.floating):
                pixels = np.clip(pixels, 0.0, 1.0) * 255.0
            pixels = np.clip(pixels, 0, 255).astype(np.uint8)
        x = torch.from_numpy(np.ascontiguousarray(pixels)).permute(2, 0, 1).unsqueeze(0).float()
        x = x.unsqueeze(2) / 255.0
        mean = torch.tensor(PIXEL_MEAN, dtype=torch.float32).view(1, 3, 1, 1, 1)
        std = torch.tensor(PIXEL_STD, dtype=torch.float32).view(1, 3, 1, 1, 1)
        x = (x - mean) / std
        x = x.squeeze(2)
        moments = self._tiled_encode_moments(x, on_progress, should_abort)
        posterior_mean, posterior_logvar = moments.float().chunk(2, dim=1)
        generator = torch.Generator(device="cpu").manual_seed(self.encode_seed)
        noise = torch.randn(posterior_mean.shape, generator=generator, dtype=torch.float32).to(posterior_mean.device)
        latents = posterior_mean + torch.exp(0.5 * posterior_logvar.clamp(-30.0, 20.0)) * noise
        latents = latents.to(torch.float16).float().cpu()
        latent_mean = torch.tensor(LATENTS_MEAN, dtype=torch.float32).view(1, 24, 1, 1, 1)
        latent_std = torch.tensor(LATENTS_STD, dtype=torch.float32).view(1, 24, 1, 1, 1)
        return (latents - latent_mean) / latent_std

    def close(self) -> None:
        self.weights.clear()
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
