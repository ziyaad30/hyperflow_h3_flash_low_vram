"""Standalone W8A8 ConvRot linear used by the MiniMax-H3 ViT3D VAE decoder."""
from __future__ import annotations

import json
import math

import torch
import torch.nn.functional as F


_HADAMARD_CACHE: dict[tuple[int, str, torch.dtype], torch.Tensor] = {}


def regular_hadamard(size: int, *, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
    """Normalized regular Hadamard matrix, order 4**k."""
    key = (size, str(device), dtype)
    if key in _HADAMARD_CACHE:
        return _HADAMARD_CACHE[key]
    if size < 4 or size & (size - 1) or int(round(math.log(size, 4))) != math.log(size, 4):
        raise ValueError("ConvRot Hadamard order must be a power of four")
    h = torch.tensor(
        [[1, 1, 1, -1], [1, 1, -1, 1], [1, -1, 1, 1], [-1, 1, 1, 1]],
        device=device, dtype=dtype,
    )
    current = 4
    while current < size:
        h = torch.kron(h, torch.tensor(
            [[1, 1, 1, -1], [1, 1, -1, 1], [1, -1, 1, 1], [-1, 1, 1, 1]],
            device=device, dtype=dtype,
        ))
        current *= 4
    h = h / math.sqrt(size)
    _HADAMARD_CACHE[key] = h
    return h


def rotate_activation(x: torch.Tensor, group_size: int) -> torch.Tensor:
    if x.shape[-1] % group_size:
        raise ValueError("ConvRot activation width is not divisible by group size")
    shape = x.shape
    grouped = x.reshape(-1, shape[-1] // group_size, group_size)
    matrix = regular_hadamard(group_size, device=x.device, dtype=x.dtype)
    return torch.matmul(grouped, matrix).reshape(shape)


def parse_quant_marker(blob: torch.Tensor) -> dict:
    raw = bytes(blob.detach().cpu().contiguous().view(torch.uint8).numpy())
    marker = json.loads(raw.split(b"\x00", 1)[0].decode("utf-8"))
    if not isinstance(marker, dict) or marker.get("format") not in (None, "int8_tensorwise"):
        raise ValueError("unsupported H3 VAE quantization marker")
    return marker


class H3Int8ConvRotLinear:
    """Inference-only per-row activation / per-output-channel weight INT8 linear."""

    def __init__(
        self,
        weight: torch.Tensor,
        weight_scale: torch.Tensor,
        bias: torch.Tensor | None,
        marker: dict,
        *,
        device: str | torch.device,
    ):
        if weight.dtype != torch.int8 or weight.ndim != 2:
            raise ValueError("ConvRot weight must be rank-two int8")
        if not bool(marker.get("convrot", False)):
            raise ValueError("H3 VAE decoder expects ConvRot-rotated int8 weights")
        self.group_size = int(marker.get("convrot_groupsize", 256))
        if self.group_size != 256:
            raise ValueError(f"unsupported ConvRot group size {self.group_size}")
        self.weight = weight.to(device=device, dtype=torch.int8).contiguous()
        scale = weight_scale.reshape(-1, 1).to(device=device, dtype=torch.float32)
        if scale.shape != (weight.shape[0], 1):
            raise ValueError("weight_scale must contain one scale per output row")
        self.weight_scale = scale
        self.bias = None if bias is None else bias.to(device=device, dtype=torch.float32)
        self.in_features = int(weight.shape[1])
        self.out_features = int(weight.shape[0])
        if self.in_features % self.group_size:
            raise ValueError("ConvRot input width must be divisible by 256")

    @torch.no_grad()
    def __call__(self, x: torch.Tensor) -> torch.Tensor:
        original = x.shape
        if original[-1] != self.in_features:
            raise ValueError(f"linear input width {original[-1]} != {self.in_features}")
        dtype = x.dtype
        x2 = x.reshape(-1, self.in_features).contiguous().float()
        x2 = rotate_activation(x2, self.group_size)
        row_max = x2.abs().amax(dim=-1, keepdim=True).clamp_min(1e-30)
        x_scale = row_max / 127.0
        xq = (x2 / x_scale).round().clamp(-128, 127).to(torch.int8)
        rows = xq.shape[0]
        if xq.is_cuda and hasattr(torch, "_int_mm"):
            pad = max(0, 17 - rows)
            if pad:
                xq = F.pad(xq, (0, 0, 0, pad))
                x_scale = F.pad(x_scale, (0, 0, 0, pad))
            try:
                wt = self.weight.t().contiguous()
                acc = torch._int_mm(xq, wt)[:rows]
                out = acc.float() * x_scale[:rows] * self.weight_scale.t()
                if self.bias is not None:
                    out = out + self.bias
            except (RuntimeError, NotImplementedError):
                dense = self.weight.float() * self.weight_scale
                out = F.linear(x2, dense, self.bias)
        else:
            dense = self.weight.float() * self.weight_scale
            out = F.linear(x2, dense, self.bias)
        return out.to(dtype=dtype).reshape(*original[:-1], self.out_features)
