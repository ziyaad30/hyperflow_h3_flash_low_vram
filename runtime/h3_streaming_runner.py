"""Memory-bounded one-block-at-a-time GGUF transformer execution."""
from __future__ import annotations

from typing import Any

import torch

from engine.transformer_block import BlockInputs
from runtime.h3_transformer_runtime import H3BlockRuntime


class H3StreamingBlockRunner:
    """Create, execute and release one real GGUF block per callback invocation."""

    def __init__(
        self,
        tensors: dict[str, Any],
        *,
        device: str | torch.device = "cuda",
        attention_backend: str = "triton",
    ):
        self.tensors = tensors
        self.device = torch.device(device)
        if attention_backend not in ("sdpa", "triton"):
            raise ValueError("attention_backend must be 'sdpa' or 'triton'")
        self.attention_backend = attention_backend

    @torch.no_grad()
    def __call__(
        self,
        stored_index: int,
        logical_index: int,
        inputs: BlockInputs,
    ) -> torch.Tensor:
        if stored_index < 0 or logical_index < 0:
            raise ValueError("stored and logical block indices must be non-negative")
        runtime = H3BlockRuntime(
            self.tensors,
            stored_index,
            device=self.device,
            attention_backend=self.attention_backend,
        )
        try:
            output = runtime(inputs)
            if output.shape != inputs.hidden.shape:
                raise RuntimeError(
                    f"block {stored_index}->{logical_index} returned {tuple(output.shape)}"
                )
            return output
        finally:
            del runtime
