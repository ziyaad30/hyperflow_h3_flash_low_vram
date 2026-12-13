"""Standalone LightVAE-Lite H3 ViT3D video decoder.

Loads the INT8 ConvRot decoder one transformer block at a time from the
safetensors file. No ComfyUI imports or full-checkpoint host copies are used.
"""
from __future__ import annotations

import math
import re
from contextlib import contextmanager
from pathlib import Path
from typing import Callable

import torch
import torch.nn.functional as F
from safetensors import safe_open

from runtime.h3_vae_int8 import H3Int8ConvRotLinear, parse_quant_marker
from runtime.h3_triton_attention import triton_attention


LATENTS_MEAN = (
    0.858090341091156, -0.9606591463088989, 1.0661640167236328, -0.5090325474739075,
    -0.2727581858634949, -1.3675414323806763, -0.2553254961967468, -0.26907554268836975,
    -0.5376840829849243, -0.0464097298681736, 0.6657370328903198, 0.19690127670764923,
    -0.5460608005523682, -0.4035342037677765, -0.23683024942874908, 0.25928452610969543,
    -0.30133944749832153, 0.211341992020607, -1.1206848621368408, 0.3581933379173279,
    -0.04225143790245056, 0.2604829967021942, 0.22864092886447906, 0.7056031823158264,
)
LATENTS_STD = (
    1.2223774194717407, 1.2767263650894165, 1.6831774711608887, 1.7549455165863037,
    1.5636216402053833, 2.194143533706665, 0.9653137922286987, 1.0569885969161987,
    0.841948926448822, 0.7729952931404114, 1.8955937623977661, 0.946841835975647,
    0.7996809482574463, 0.44988900423049927, 0.7197399735450745, 0.6936293244361877,
    2.961095094680786, 2.7694199085235596, 3.0496184825897217, 2.1088054180145264,
    3.276226282119751, 3.1627357006073, 2.2816812992095947, 2.6127843856811523,
)
PIXEL_MEAN = (0.485, 0.456, 0.406)
PIXEL_STD = (0.229, 0.224, 0.225)


def _token_ids(t: int, h: int, w: int, device: torch.device) -> torch.Tensor:
    axes = []
    for n in (t, h, w):
        coords = (torch.arange(n, device=device, dtype=torch.float32) + 0.5) / n
        axes.append(coords * 2.0 - 1.0)
    return torch.stack(torch.meshgrid(*axes, indexing="ij"), dim=-1).reshape(1, -1, 3)


def _rope_tables(ids: torch.Tensor, *, dim: int = 48, theta: float = 100.0):
    n_dim = 3
    step = 2 * n_dim / dim
    exponents = torch.arange(0, 1, step, device=ids.device, dtype=torch.float32)
    inv = 1.0 / (theta ** exponents)
    angles = 2.0 * math.pi * ids.float().unsqueeze(-1) * inv
    angles = angles.flatten(2, 3)
    cos = torch.cat((angles.cos(), angles.cos()), dim=-1).unsqueeze(2)
    sin = torch.cat((angles.sin(), angles.sin()), dim=-1).unsqueeze(2)
    return cos, sin


def _apply_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    rotary = cos.shape[-1]
    cos = cos.to(dtype=x.dtype)
    sin = sin.to(dtype=x.dtype)
    first, second = x[..., :rotary // 2], x[..., rotary // 2:rotary]
    rotated = torch.cat((-second, first), dim=-1)
    return torch.cat((x[..., :rotary] * cos + rotated * sin, x[..., rotary:]), dim=-1)


def _unpatchify(output: torch.Tensor, t: int, h: int, w: int,
                out_channels: int = 3, patch_t: int = 4, patch: int = 16) -> torch.Tensor:
    x = output.reshape(1, t, h, w, out_channels, patch_t, patch, patch)
    x = x.permute(0, 4, 1, 5, 2, 6, 3, 7)
    return x.reshape(1, out_channels, t * patch_t, h * patch, w * patch)


class _VAEBlock:
    def __init__(self, f, index: int, device: torch.device, dim: int = 2048,
                 heads: int = 32, head_dim: int = 64, eps: float = 1e-5):
        p = f"decoder.transformer_blocks.{index}."
        self.device, self.dim, self.heads, self.head_dim, self.eps = device, dim, heads, head_dim, eps

        def tensor(name: str):
            return f.get_tensor(p + name).to(device)

        def linear(stem: str):
            marker = parse_quant_marker(f.get_tensor(p + stem + ".comfy_quant"))
            return H3Int8ConvRotLinear(
                f.get_tensor(p + stem + ".weight"),
                f.get_tensor(p + stem + ".weight_scale"),
                f.get_tensor(p + stem + ".bias") if p + stem + ".bias" in f.keys() else None,
                marker,
                device=device,
            )

        self.norm1 = tensor("norm1.weight").float()
        self.norm2 = tensor("norm2.weight").float()
        self.scale1 = tensor("scale1").float()
        self.scale2 = tensor("scale2").float()
        self.qkv = linear("attn.to_qkv")
        self.out = linear("attn.to_out")
        self.ff1 = linear("ff.w1")
        self.ff2 = linear("ff.w2")

    @torch.no_grad()
    def __call__(self, x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
        b, s, _ = x.shape
        n = F.rms_norm(x, (self.dim,), self.norm1.to(x.dtype), self.eps)
        qkv = self.qkv(n).reshape(b, s, self.heads, 3 * self.head_dim)
        q, k, v = qkv.chunk(3, dim=-1)
        q = F.rms_norm(q, (self.head_dim,), None, self.eps)
        k = F.rms_norm(k, (self.head_dim,), None, self.eps)
        q, k = _apply_rope(q, cos, sin), _apply_rope(k, cos, sin)
        if q.is_cuda:
            attended = triton_attention(q[0].contiguous(), k[0].contiguous(), v[0].contiguous())
            attended = attended.reshape(1, s, self.dim)
        else:
            qh, kh, vh = q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2)
            attended = F.scaled_dot_product_attention(qh, kh, vh, dropout_p=0.0, is_causal=False)
            attended = attended.transpose(1, 2).reshape(1, s, self.dim)
        x = x + self.out(attended) * self.scale1.to(x.dtype)
        n = F.rms_norm(x, (self.dim,), self.norm2.to(x.dtype), self.eps)
        gate, up = self.ff1(n).chunk(2, dim=-1)
        ff = self.ff2(F.silu(gate) * up)
        return x + ff * self.scale2.to(x.dtype)


class H3LightVAELiteVideoDecoder:
    """Tiled, temporal-chunked ViT3D decoder for the LightVAE-Lite INT8 ConvRot file."""

    def __init__(
        self,
        checkpoint_path: str | Path,
        *,
        device: str | torch.device = "cuda",
        tile_size: int = 256,
        tile_overlap_min: int = 64,
        decode_dtype: torch.dtype = torch.float16,
    ):
        self.path = str(checkpoint_path)
        self.device = torch.device(device)
        self.tile_size = int(tile_size)
        self.tile_overlap_min = int(tile_overlap_min)
        self.decode_dtype = decode_dtype
        if self.tile_size <= 0 or self.tile_overlap_min < 0:
            raise ValueError("invalid VAE tile geometry")
        self.vae_ratio = 16
        self.vae_ratio_t = 4
        self.clip_length = 17
        self.token_drop = 3
        self.tokens_chunk_size = math.ceil(self.clip_length / self.vae_ratio_t)
        self.token_overlap = (-self.token_drop) % self.tokens_chunk_size
        self.frame_pre_padding = (-self.clip_length) % self.vae_ratio_t
        self.frame_overlap = max(self.token_overlap * self.vae_ratio_t - self.frame_pre_padding, 0)
        with safe_open(self.path, framework="pt", device="cpu") as f:
            keys = set(f.keys())
            layers = sorted({
                int(m.group(1)) for key in keys
                if (m := re.match(r"decoder\.transformer_blocks\.(\d+)\.attn\.to_qkv\.weight$", key))
            })
            if not layers or layers != list(range(len(layers))):
                raise ValueError("LightVAE-Lite decoder transformer block inventory is incomplete")
            self.num_layers = len(layers)
            xw = f.get_tensor("decoder.x_embedder.weight")
            self.dim = int(xw.shape[0])
            self.in_channels = int(xw.shape[1])
            qkv = f.get_tensor("decoder.transformer_blocks.0.attn.to_qkv.weight")
            if int(qkv.shape[0]) % (3 * 64):
                raise ValueError("VAE fused QKV width is incompatible with 64D heads")
            self.head_dim = 64
            self.heads = int(qkv.shape[0]) // (3 * self.head_dim)
            self.x_embedder_weight = xw.to(self.device, dtype=self.decode_dtype)
            self.x_embedder_bias = f.get_tensor("decoder.x_embedder.bias").to(self.device, dtype=self.decode_dtype)
            self.register_tokens = f.get_tensor("decoder.register_tokens").to(self.device, dtype=self.decode_dtype)
            self.norm_out_weight = f.get_tensor("decoder.norm_out.weight").to(self.device, dtype=self.decode_dtype)
            self.norm_out_bias = f.get_tensor("decoder.norm_out.bias").to(self.device, dtype=self.decode_dtype)
            self.proj_out_weight = f.get_tensor("decoder.proj_out.weight").to(self.device, dtype=self.decode_dtype)
            self.proj_out_bias = f.get_tensor("decoder.proj_out.bias").to(self.device, dtype=self.decode_dtype)
            self.post_quant_weight = f.get_tensor("post_quant_conv.weight").to(self.device, dtype=self.decode_dtype)
            self.post_quant_bias = f.get_tensor("post_quant_conv.bias").to(self.device, dtype=self.decode_dtype)
        if self.in_channels != 24 or self.dim != self.heads * self.head_dim:
            raise ValueError("unexpected LightVAE-Lite ViT3D decoder dimensions")
        if self.register_tokens.shape[1] != 4:
            raise ValueError("expected four learned VAE register tokens")

    def _split_tiles(self, input_len: int):
        if self.tile_size >= input_len:
            return [0], [input_len], []
        n = math.ceil(input_len / self.tile_size)
        while True:
            overlaps = [self.tile_overlap_min] * (n - 1)
            remaining = self.tile_size * n - sum(overlaps) - input_len
            if remaining < 0:
                n += 1
            else:
                break
        remaining_units = remaining // self.vae_ratio
        for i in range(remaining_units):
            overlaps[i % (n - 1)] += self.vae_ratio
        starts = [0]
        for i in range(n - 1):
            starts.append(starts[-1] + self.tile_size - overlaps[i])
        return starts, [self.tile_size] * n, overlaps

    @staticmethod
    def _blend(a: torch.Tensor, b: torch.Tensor, extent: int, dim: int) -> torch.Tensor:
        extent = min(a.shape[dim], b.shape[dim], extent)
        pos = torch.arange(extent, device=b.device, dtype=b.dtype)
        wa, wb = 1 - pos / extent, pos / extent
        shape = [1] * a.ndim
        shape[dim] = extent
        wa, wb = wa.view(shape), wb.view(shape)
        sa, sb = [slice(None)] * a.ndim, [slice(None)] * b.ndim
        sa[dim], sb[dim] = slice(-extent, None), slice(0, extent)
        mixed = a[tuple(sa)] * wa + b[tuple(sb)] * wb
        if extent < b.shape[dim]:
            rest = [slice(None)] * b.ndim
            rest[dim] = slice(extent, None)
            return torch.cat((mixed, b[tuple(rest)]), dim=dim)
        return mixed

    def _prepare_tile(self, z: torch.Tensor):
        b, c, t, h, w = z.shape
        tokens = z.flatten(2).transpose(1, 2)
        hidden = F.linear(tokens, self.x_embedder_weight, self.x_embedder_bias)
        suffix = torch.cat((self.register_tokens.expand(b, -1, -1),
                            torch.zeros_like(hidden[:, :1])), dim=1)
        hidden = torch.cat((hidden, suffix), dim=1)
        ids = _token_ids(t, h, w, z.device)
        ids = torch.cat((ids, torch.zeros((1, 5, 3), device=z.device)), dim=1)
        cos, sin = _rope_tables(ids)
        return hidden, cos, sin, t, h, w

    @torch.no_grad()
    def _decode_tile_group(self, f, tiles: list[torch.Tensor], on_layer: Callable[[int], None] | None,
                           should_abort: Callable[[], bool] | None = None):
        states = [self._prepare_tile(tile) for tile in tiles]
        for index in range(self.num_layers):
            if should_abort is not None and should_abort():
                raise InterruptedError("H3 video VAE decode cancelled")
            block = _VAEBlock(f, index, self.device, self.dim, self.heads, self.head_dim)
            updated = []
            for hidden, cos, sin, t, h, w in states:
                updated.append((block(hidden, cos, sin), cos, sin, t, h, w))
            states = updated
            del block
            if on_layer is not None:
                on_layer(index + 1)
        outputs = []
        for hidden, _, _, t, h, w in states:
            norm = F.layer_norm(hidden, (self.dim,), self.norm_out_weight,
                                self.norm_out_bias, eps=1e-5)
            projected = F.linear(norm, self.proj_out_weight, self.proj_out_bias)
            projected = projected[:, :t * h * w]
            decoded = _unpatchify(projected[0], t, h, w)
            outputs.append(decoded.float().cpu())
        return outputs

    def _decode_spatial_tiled(self, f, z: torch.Tensor, on_layer=None,
                              should_abort: Callable[[], bool] | None = None) -> torch.Tensor:
        _, _, _, latent_h, latent_w = z.shape
        pixel_h, pixel_w = latent_h * self.vae_ratio, latent_w * self.vae_ratio
        y_idx, y_len, y_overlap = self._split_tiles(pixel_h)
        x_idx, x_len, x_overlap = self._split_tiles(pixel_w)
        tiles, coords = [], []
        for i, (y0, yh) in enumerate(zip(y_idx, y_len)):
            for j, (x0, xw) in enumerate(zip(x_idx, x_len)):
                tile = z[..., y0 // self.vae_ratio:(y0 + yh) // self.vae_ratio,
                         x0 // self.vae_ratio:(x0 + xw) // self.vae_ratio]
                tiles.append(tile)
                coords.append((i, j))
        decoded_tiles = self._decode_tile_group(f, tiles, on_layer, should_abort)
        rows = []
        for i in range(len(y_idx)):
            row = [decoded_tiles[i * len(x_idx) + j] for j in range(len(x_idx))]
            rows.append(row)
        canvas = None
        strip = None
        out_y = 0
        for i, row in enumerate(rows):
            new_strip = None
            left_tail = None
            out_x = 0
            tile_height = 0
            for j, tile in enumerate(row):
                if i > 0:
                    reference = strip[..., :, x_idx[j]:x_idx[j] + x_len[j]]
                    tile = self._blend(reference, tile, y_overlap[i - 1], dim=-2)
                if j > 0:
                    tile = self._blend(left_tail, tile, x_overlap[j - 1], dim=-1)
                left_tail = tile[..., :, -x_overlap[j]:].clone() if j < len(x_idx) - 1 else None
                if j < len(x_idx) - 1:
                    tile = tile[..., :, :-x_overlap[j]]
                if canvas is None:
                    canvas = torch.empty((*tile.shape[:-2], pixel_h, pixel_w), dtype=torch.float32)
                if i < len(y_idx) - 1:
                    if new_strip is None:
                        new_strip = torch.empty((*tile.shape[:-2], y_overlap[i], pixel_w), dtype=torch.float32)
                    new_strip[..., :, out_x:out_x + tile.shape[-1]] = tile[..., -y_overlap[i]:, :]
                    tile = tile[..., :-y_overlap[i], :]
                tile_height = tile.shape[-2]
                canvas[..., out_y:out_y + tile_height, out_x:out_x + tile.shape[-1]] = tile
                out_x += tile.shape[-1]
            strip = new_strip
            out_y += tile_height
        return canvas

    def _decode_temporal_pad_frames(self, z_len: int, pad_tokens: int) -> int:
        if pad_tokens <= 0:
            return 0
        intra_tail = self.clip_length % self.vae_ratio_t
        if intra_tail == 0:
            return pad_tokens * self.vae_ratio_t
        z_before = z_len - pad_tokens
        return sum(
            intra_tail if (z_before + k) % self.tokens_chunk_size == 0 else self.vae_ratio_t
            for k in range(pad_tokens)
        )

    def _decode_temporal_chunks(self, z_len: int) -> tuple[int, int]:
        pseudo = z_len + self.token_drop
        pad = (-pseudo) % self.tokens_chunk_size
        pseudo += pad
        chunks = pseudo // self.tokens_chunk_size - int(self.token_drop > 0)
        if chunks < 1:
            pad += self.tokens_chunk_size
            chunks += 1
        return pad, chunks

    def _decode_temporal_frame_plan(self, z_len: int, chunks: int, pad_tokens: int) -> int:
        chunk_dec = self.tokens_chunk_size * self.vae_ratio_t
        split_count = int(self.token_drop > 0) + 1
        total_frames = 0
        final_overlap = 0
        for i in range(chunks):
            start = i * self.tokens_chunk_size
            end = start + self.tokens_chunk_size + self.token_overlap
            clip_token_len = max(0, min(end, z_len) - min(start, z_len))
            clip_frames = clip_token_len * self.vae_ratio_t
            for j in range(split_count):
                f0 = j * chunk_dec
                f1 = min(f0 + chunk_dec, clip_frames)
                count = max(0, f1 - f0 - self.frame_pre_padding)
                if j == 0:
                    total_frames += count
                else:
                    final_overlap = count
        return total_frames + final_overlap - self._decode_temporal_pad_frames(z_len, pad_tokens)

    @staticmethod
    def _write_part(output: torch.Tensor, part: torch.Tensor, write_pos: int) -> int:
        count = min(part.shape[2], max(0, output.shape[2] - write_pos))
        if count:
            output[:, :, write_pos:write_pos + count].copy_(part[:, :, :count])
            write_pos += count
        return write_pos

    @torch.no_grad()
    def decode(self, latents: torch.Tensor, on_layer: Callable[[int], None] | None = None,
               should_abort: Callable[[], bool] | None = None) -> torch.Tensor:
        if latents.ndim != 5 or latents.shape[1] != 24:
            raise ValueError("H3 video latents must be [1,24,T,H,W]")
        if latents.shape[0] != 1:
            raise ValueError("LightVAE-Lite decoder currently supports batch size one")
        z = latents.to(self.device, dtype=self.decode_dtype)
        mean = torch.tensor(LATENTS_MEAN, device=self.device, dtype=z.dtype).view(1, 24, 1, 1, 1)
        std = torch.tensor(LATENTS_STD, device=self.device, dtype=z.dtype).view(1, 24, 1, 1, 1)
        z = z * std + mean

        with safe_open(self.path, framework="pt", device="cpu") as f:
            pqw = f.get_tensor("post_quant_conv.weight").to(self.device, dtype=self.decode_dtype)
            pqb = f.get_tensor("post_quant_conv.bias").to(self.device, dtype=self.decode_dtype)
            z = F.conv3d(z, pqw, pqb)
            z_len = z.shape[2]
            pad_tokens, chunks = self._decode_temporal_chunks(z_len)
            if pad_tokens:
                z = torch.cat((z, z[:, :, -1:].repeat(1, 1, pad_tokens, 1, 1)), dim=2)
            frames = self._decode_temporal_frame_plan(z_len + pad_tokens, chunks, pad_tokens)
            output = torch.empty((1, 3, frames, latents.shape[-2] * 16,
                                  latents.shape[-1] * 16), dtype=torch.float32, device="cpu")
            dec_overlap = None
            write_pos = 0
            chunk_dec = self.tokens_chunk_size * self.vae_ratio_t
            for chunk_index in range(chunks):
                if should_abort is not None and should_abort():
                    raise InterruptedError("H3 video VAE decode cancelled")
                start = chunk_index * self.tokens_chunk_size
                end = start + self.tokens_chunk_size + self.token_overlap
                clip_z = z[:, :, start:end]
                clip_dec = self._decode_spatial_tiled(f, clip_z, on_layer, should_abort)
                split_count = int(self.token_drop > 0) + 1
                for part_index in range(split_count):
                    f0 = part_index * chunk_dec
                    f1 = min(f0 + chunk_dec, clip_dec.shape[2])
                    part = clip_dec[:, :, f0:f1]
                    part = part[:, :, self.frame_pre_padding:]
                    if part_index == 0:
                        if dec_overlap is not None:
                            part = self._blend(dec_overlap, part, self.frame_overlap, dim=-3)
                            dec_overlap = None
                        write_pos = self._write_part(output, part, write_pos)
                    else:
                        dec_overlap = part.contiguous()
                if chunk_index == chunks - 1 and dec_overlap is not None:
                    write_pos = self._write_part(output, dec_overlap, write_pos)
                    dec_overlap = None
                del clip_dec, clip_z
        if write_pos != frames:
            raise RuntimeError(f"video decoder wrote {write_pos} frames, expected {frames}")
        pixel_mean = torch.tensor(PIXEL_MEAN, device="cpu").view(1, 3, 1, 1, 1)
        pixel_std = torch.tensor(PIXEL_STD, device="cpu").view(1, 3, 1, 1, 1)
        return (output * pixel_std + pixel_mean).clamp_(0.0, 1.0)
