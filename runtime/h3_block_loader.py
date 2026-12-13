"""Checkpoint-driven MiniMax-H3 GGUF projection dispatch.

Weights are decoded one projection at a time. Factorized projections execute as
two linears; their factors are never merged into a dense matrix.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from gguf.quants import dequantize
from runtime.h3_triton_gemm import triton_linear


@dataclass(frozen=True)
class TensorRef:
    name: str
    tensor: Any
    quant: str


@dataclass(frozen=True)
class LinearSpec:
    name: str
    kind: str
    output_features: int
    input_features: int
    rank: int = 0
    dense: TensorRef | None = None
    down: TensorRef | None = None
    up: TensorRef | None = None


def _qname(t: Any) -> str:
    return getattr(t.tensor_type, "name", str(t.tensor_type))


def _ref(tensors: dict[str, Any], name: str) -> TensorRef:
    t = tensors.get(name)
    if t is None:
        raise KeyError("missing tensor: " + name)
    return TensorRef(name, t, _qname(t))


def _linear_spec(tensors: dict[str, Any], prefix: str, stem: str,
                 out_features: int, in_features: int) -> LinearSpec:
    dense_name = prefix + stem + ".weight"
    down_name = prefix + stem + ".down.weight"
    up_name = prefix + stem + ".up.weight"
    if dense_name in tensors:
        return LinearSpec(stem, "dense", out_features, in_features,
                          dense=_ref(tensors, dense_name))
    if down_name in tensors and up_name in tensors:
        down = _ref(tensors, down_name)
        up = _ref(tensors, up_name)
        rank = int(down.tensor.shape[-1])
        if rank <= 0:
            raise ValueError("invalid factor rank: " + down.name)
        return LinearSpec(stem, "factorized", out_features, in_features,
                          rank=rank, down=down, up=up)
    raise KeyError("incomplete projection: " + prefix + stem)


def _decode(ref: TensorRef, rows: int, cols: int,
            device: torch.device | str, dtype: torch.dtype) -> torch.Tensor:
    # GGUF stores packed matrix dimensions in reversed order. The quantized
    # payload is reshaped by logical output rows before reference dequantization.
    block_bytes = {"Q4_K": 144, "Q6_K": 210}.get(ref.quant)
    if block_bytes is None:
        raise TypeError("unsupported projection quantization: " + ref.quant)
    if cols % 256:
        raise ValueError("quantized input width must be divisible by 256")
    raw = np.ascontiguousarray(np.asarray(ref.tensor.data, dtype=np.uint8)
                               .reshape(rows, -1))
    expected = rows * (cols // 256) * block_bytes
    if raw.nbytes != expected:
        raise ValueError(f"packed size mismatch for {ref.name}: {raw.nbytes}!={expected}")
    matrix = dequantize(raw, ref.tensor.tensor_type)
    if matrix.shape != (rows, cols):
        raise ValueError("decoded shape mismatch: " + ref.name)
    return torch.from_numpy(np.asarray(matrix, dtype=np.float32).copy()).to(
        device=device, dtype=dtype)


def apply_linear(x: torch.Tensor, spec: LinearSpec) -> torch.Tensor:
    """Apply dense or low-rank projection without constructing merged weights."""
    if x.shape[-1] != spec.input_features:
        raise ValueError(f"{spec.name}: input width {x.shape[-1]} != {spec.input_features}")
    if spec.kind == "dense":
        if x.is_cuda and spec.dense.quant in ("Q4_K", "Q6_K"):
            return triton_linear(x, spec.dense, spec.output_features, spec.input_features)
        w = _decode(spec.dense, spec.output_features, spec.input_features,
                    x.device, x.dtype)
        try:
            return F.linear(x, w)
        finally:
            del w
    if spec.kind == "factorized":
        if x.is_cuda and spec.down.quant in ("Q4_K", "Q6_K") and spec.up.quant in ("Q4_K", "Q6_K"):
            hidden = triton_linear(x, spec.down, spec.rank, spec.input_features)
            return triton_linear(hidden, spec.up, spec.output_features, spec.rank)
        down = _decode(spec.down, spec.rank, spec.input_features, x.device, x.dtype)
        hidden = F.linear(x, down)
        del down
        up = _decode(spec.up, spec.output_features, spec.rank, x.device, x.dtype)
        try:
            return F.linear(hidden, up)
        finally:
            del up, hidden
    raise ValueError("unknown projection kind: " + spec.kind)


class H3BlockDispatch:
    """Metadata-only dispatch for one checkpoint transformer block."""

    def __init__(self, tensors: dict[str, Any], block_index: int,
                 hidden: int = 5376, attention_width: int = 7168,
                 mlp_inner: int = 14336):
        p = f"blocks.{block_index}."
        self.block_index = block_index
        # Decoded host copies of small per-block auxiliaries are retained for
        # the runner lifetime. Projection matrices remain mmap-backed refs.
        self.host_auxiliary: dict[str, torch.Tensor] = {}
        self.shared = {
            key: _ref(tensors, p + suffix)
            for key, suffix in {
                "adaln_weight": "adaln_proj.linear.weight",
                "adaln_bias": "adaln_proj.linear.bias",
                "norm1": "norm1.weight",
                "norm2": "norm2.weight",
                "q_norm": "attn.q_norm.weight",
                "k_norm": "attn.k_norm.weight",
            }.items()
        }
        fused = p + "attn.qkv_proj.weight"
        factor_keys = [p + f"attn.{k}_proj.down.weight" for k in ("q", "k", "v")]
        if fused in tensors:
            self.qkv_kind = "fused"
            self.qkv = _ref(tensors, fused)
            self.qkv_factors = None
        elif all(k in tensors and k[:-len("down.weight")] + "up.weight" in tensors
                 for k in factor_keys):
            self.qkv_kind = "factorized"
            self.qkv = None
            self.qkv_factors = tuple(
                _linear_spec(tensors, p, f"attn.{k}_proj", attention_width, hidden)
                for k in ("q", "k", "v"))
        else:
            raise KeyError(f"block {block_index}: incomplete QKV projection")

        self.out = _linear_spec(tensors, p, "attn.out_proj", hidden, attention_width)
        self.fc1 = _linear_spec(tensors, p, "mlp.fc1", 2 * mlp_inner, hidden)
        self.fc2 = _linear_spec(tensors, p, "mlp.fc2", hidden, mlp_inner)

    def describe(self) -> dict[str, Any]:
        return {
            "block": self.block_index,
            "qkv": self.qkv_kind,
            "out": self.out.kind,
            "fc1": self.fc1.kind,
            "fc2": self.fc2.kind,
            "ranks": {
                "q": self.qkv_factors[0].rank,
                "k": self.qkv_factors[1].rank,
                "v": self.qkv_factors[2].rank,
                "out": self.out.rank,
                "fc1": self.fc1.rank,
                "fc2": self.fc2.rank,
            } if self.qkv_factors else {
                key: spec.rank for key, spec in
                (("out", self.out), ("fc1", self.fc1), ("fc2", self.fc2))
                if spec.kind == "factorized"
            },
        }

    def project_qkv(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        if self.qkv_kind == "fused":
            spec = LinearSpec("qkv", "dense", 3 * 7168, 5376, dense=self.qkv)
            packed = apply_linear(x, spec)
            return packed.split(7168, dim=-1)
        return tuple(apply_linear(x, spec) for spec in self.qkv_factors)
