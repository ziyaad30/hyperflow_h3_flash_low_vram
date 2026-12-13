"""Checkpoint-driven MiniMax-H3 block projection dispatch.

GGUF tensor shapes are kept in reader order. For factorised linears, down is
[in_features, rank] and up is [rank, out_features] in GGUF order.
"""
from __future__ import annotations
from dataclasses import dataclass
from typing import Mapping, Sequence

SHARED_SUFFIXES = (
    "adaln_proj.linear.weight", "adaln_proj.linear.bias",
    "norm1.weight", "norm2.weight",
    "attn.q_norm.weight", "attn.k_norm.weight",
)
PROJECTIONS = {
    "out": "attn.out_proj",
    "fc1": "mlp.fc1",
    "fc2": "mlp.fc2",
}

@dataclass(frozen=True)
class ProjectionSpec:
    name: str
    mode: str
    quant: str
    dense_shape: tuple[int, ...] | None = None
    down_shape: tuple[int, ...] | None = None
    up_shape: tuple[int, ...] | None = None
    rank: int | None = None

@dataclass(frozen=True)
class BlockSpec:
    index: int
    qkv: ProjectionSpec
    out: ProjectionSpec
    fc1: ProjectionSpec
    fc2: ProjectionSpec
    missing_shared: tuple[str, ...]

    @property
    def layout(self) -> str:
        return "/".join((self.qkv.mode, self.out.mode, self.fc1.mode, self.fc2.mode))

def _shape(t: object) -> tuple[int, ...]:
    return tuple(int(x) for x in t.shape)

def _quant(t: object) -> str:
    return getattr(t.tensor_type, "name", str(t.tensor_type))

def _projection(tensors: Mapping[str, object], prefix: str, logical: str,
                *, allow_fused: bool = False) -> ProjectionSpec:
    if allow_fused:
        key = prefix + "attn.qkv_proj.weight"
        if key in tensors:
            t = tensors[key]
            return ProjectionSpec("qkv", "fused", _quant(t), dense_shape=_shape(t))
        parts = []
        for part in ("q", "k", "v"):
            parts.append(_factor(tensors, prefix + f"attn.{part}_proj", part))
        return ProjectionSpec("qkv", "factorized", "+".join(p.quant for p in parts),
                              down_shape=tuple(p.rank or 0 for p in parts),
                              up_shape=tuple(p.rank or 0 for p in parts),
                              rank=None)
    return _factor(tensors, prefix + logical, logical)

def _factor(tensors: Mapping[str, object], base: str, label: str) -> ProjectionSpec:
    dense = base + ".weight"
    down, up = base + ".down.weight", base + ".up.weight"
    if dense in tensors:
        t = tensors[dense]
        return ProjectionSpec(label, "dense", _quant(t), dense_shape=_shape(t))
    if down in tensors and up in tensors:
        d, u = tensors[down], tensors[up]
        ds, us = _shape(d), _shape(u)
        if len(ds) != 2 or len(us) != 2 or ds[-1] != us[0]:
            raise ValueError(f"{base}: incompatible factor shapes {ds}/{us}")
        return ProjectionSpec(label, "factorized", _quant(d),
                              down_shape=ds, up_shape=us, rank=ds[-1])
    raise ValueError(f"{base}: incomplete projection")

def build_block_dispatch(tensors: Mapping[str, object], block_count: int = 47) -> tuple[BlockSpec, ...]:
    indices = sorted({int(k.split(".")[1]) for k in tensors
                      if k.startswith("blocks.") and len(k.split(".")) > 2
                      and k.split(".")[1].isdigit()})
    if indices != list(range(block_count)):
        raise ValueError(f"expected block indices 0..{block_count-1}, got {indices[:4]}..{indices[-4:]}")
    result = []
    for i in indices:
        p = f"blocks.{i}."
        qkv = _projection(tensors, p, "attn.qkv_proj", allow_fused=True)
        specs = {key: _projection(tensors, p, name) for key, name in PROJECTIONS.items()}
        missing = tuple(s for s in SHARED_SUFFIXES if p + s not in tensors)
        if missing:
            raise ValueError(f"block {i}: missing shared tensors {missing}")
        result.append(BlockSpec(i, qkv, specs["out"], specs["fc1"], specs["fc2"], missing))
    return tuple(result)

def dispatch_summary(blocks: Sequence[BlockSpec]) -> dict:
    counts: dict[str, int] = {}
    for b in blocks:
        counts[b.layout] = counts.get(b.layout, 0) + 1
    return {"blocks": len(blocks), "layout_counts": counts}
