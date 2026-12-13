"""Qwen3-VL-4B block-24 to MiniMax-H3 5120D conditioning projection."""
from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path

import torch
from safetensors.torch import load_file


@dataclass(frozen=True)
class H3TextConditioning:
    embeddings: torch.Tensor
    token_tags: torch.Tensor


class H3ClipProjection:
    """Apply the user's validated 2560D -> 5120D ClipProj calibration."""

    def __init__(self, path: str | Path, device: str | torch.device = "cuda"):
        self.device = torch.device(device)
        tensors = load_file(str(path), device="cpu")
        required = ("W", "mean_in", "std_in", "mean_out", "std_out", "sink_out")
        missing = [name for name in required if name not in tensors]
        if missing:
            raise KeyError(f"ClipProj missing tensors: {missing}")
        expected = {
            "W": (2560, 5120),
            "mean_in": (2560,),
            "std_in": (2560,),
            "mean_out": (5120,),
            "std_out": (5120,),
            "sink_out": (5120,),
        }
        for name, shape in expected.items():
            if tuple(tensors[name].shape) != shape:
                raise ValueError(f"ClipProj {name} shape {tuple(tensors[name].shape)} != {shape}")
            if not torch.isfinite(tensors[name]).all():
                raise ValueError(f"ClipProj {name} contains non-finite values")
        if bool((tensors["std_in"].abs() < 1e-12).any()):
            raise ValueError("ClipProj std_in contains zero/near-zero values")
        self.W = tensors["W"].to(self.device, dtype=torch.float32)
        self.mean_in = tensors["mean_in"].to(self.device, dtype=torch.float32)
        self.std_in = tensors["std_in"].to(self.device, dtype=torch.float32)
        self.mean_out = tensors["mean_out"].to(self.device, dtype=torch.float32)
        self.std_out = tensors["std_out"].to(self.device, dtype=torch.float32)
        self.sink_out = tensors["sink_out"].to(self.device, dtype=torch.float32)

    @torch.no_grad()
    def __call__(self, hidden_states: torch.Tensor) -> torch.Tensor:
        if hidden_states.ndim == 3:
            if hidden_states.shape[0] != 1:
                raise ValueError("Qwen block-24 hidden states must have batch size one")
            hidden_states = hidden_states[0]
        if hidden_states.ndim != 2 or hidden_states.shape[-1] != 2560:
            raise ValueError("Qwen block-24 output must be [tokens,2560]")
        if hidden_states.shape[0] < 1:
            raise ValueError("Qwen block-24 output cannot be empty")
        h = hidden_states.to(device=self.device, dtype=torch.float32)
        projected = ((h - self.mean_in) / self.std_in) @ self.W
        projected = projected * self.std_out + self.mean_out
        projected[0] = self.sink_out
        if not torch.isfinite(projected).all():
            raise FloatingPointError("ClipProj produced non-finite H3 conditioning")
        return projected


class H3TextConditioner:
    """Adapt text-only or Qwen3-VL image+text block-24 capture to H3 conditioning."""

    def __init__(
        self,
        capture_block24: Callable[[str], torch.Tensor],
        projection: H3ClipProjection,
        capture_vision_block24: Callable[[str, Sequence[object], Sequence[str]], tuple[torch.Tensor, torch.Tensor]] | None = None,
    ):
        self.capture_block24 = capture_block24
        self.capture_vision_block24 = capture_vision_block24
        self.projection = projection

    @torch.no_grad()
    def encode(
        self,
        prompt: str,
        *,
        keyframes: Sequence[object] = (),
        keyframe_anchors: Sequence[str] = (),
    ) -> H3TextConditioning:
        if not isinstance(prompt, str) or not prompt.strip():
            raise ValueError("prompt must be a non-empty string")
        if keyframes and self.capture_vision_block24 is not None:
            if len(keyframes) != len(keyframe_anchors):
                raise ValueError("keyframes and keyframe_anchors must have matching lengths")
            captured = self.capture_vision_block24(prompt, keyframes, keyframe_anchors)
            if not isinstance(captured, tuple) or len(captured) != 2:
                raise TypeError("vision capture must return (hidden_states, token_tags)")
            hidden, tags = captured
        else:
            # H3 keyframes use a separate LightVAE stream; Qwen conditioning
            # remains text-only unless an explicit vision callback is supplied.
            hidden = self.capture_block24(prompt)
            if hidden.ndim == 3:
                token_count = hidden.shape[1]
            elif hidden.ndim == 2:
                token_count = hidden.shape[0]
            else:
                raise ValueError("Qwen block-24 capture returned an invalid rank")
            tags = torch.ones(token_count, dtype=torch.long)

        if hidden.ndim == 3:
            if hidden.shape[0] != 1:
                raise ValueError("Qwen block-24 hidden states must have batch size one")
            token_count = hidden.shape[1]
        elif hidden.ndim == 2:
            token_count = hidden.shape[0]
        else:
            raise ValueError("Qwen block-24 hidden states must be rank two or three")
        tags = torch.as_tensor(tags, dtype=torch.long).flatten()
        if tags.shape != (token_count,):
            raise ValueError("Qwen vision/text token tags do not match captured token count")
        if bool(((tags < 0) | (tags > 1)).any()):
            raise ValueError("Qwen conditioning tags must be 0=video or 1=text")
        return H3TextConditioning(self.projection(hidden), tags)

    @torch.no_grad()
    def __call__(self, prompt: str) -> torch.Tensor:
        return self.encode(prompt).embeddings
