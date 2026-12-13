"""Memory-bounded one-block-at-a-time GGUF transformer execution."""
from __future__ import annotations

from typing import Any

import json
import torch

from runtime.h3_working_set import trim_process_working_set

from engine.transformer_block import BlockInputs
from runtime.h3_block_loader import H3BlockDispatch
from runtime.h3_transformer_runtime import H3BlockRuntime


class H3StreamingBlockRunner:
    """Create, execute and release one real GGUF block per callback invocation."""

    def __init__(
        self,
        tensors: dict[str, Any],
        *,
        device: str | torch.device = "cuda",
        attention_backend: str = "triton",
        trim_block_interval: int = 7,
        trim_enabled: bool = False,
    ):
        self.tensors = tensors
        self.device = torch.device(device)
        if attention_backend not in ("sdpa", "triton"):
            raise ValueError("attention_backend must be 'sdpa' or 'triton'")
        self.attention_backend = attention_backend
        if isinstance(trim_block_interval, bool) or int(trim_block_interval) <= 0:
            raise ValueError("trim_block_interval must be a positive integer")
        self.trim_block_interval = int(trim_block_interval)
        self.trim_enabled = bool(trim_enabled)
        # Cache metadata-only dispatch objects for the lifetime of the GGUF
        # reader. TensorRefs keep mmap-backed projection payloads; no matrix
        # is decoded or copied to CUDA by constructing this cache.
        self.dispatches: dict[int, H3BlockDispatch] = {}

    @torch.no_grad()
    def __call__(
        self,
        stored_index: int,
        logical_index: int,
        inputs: BlockInputs,
    ) -> torch.Tensor:
        if stored_index < 0 or logical_index < 0:
            raise ValueError("stored and logical block indices must be non-negative")
        dispatch = self.dispatches.get(stored_index)
        if dispatch is None:
            dispatch = H3BlockDispatch(self.tensors, stored_index)
            self.dispatches[stored_index] = dispatch
        runtime = H3BlockRuntime(
            self.tensors,
            stored_index,
            device=self.device,
            attention_backend=self.attention_backend,
            dispatch=dispatch,
        )
        try:
            output = runtime(inputs)
            if output.shape != inputs.hidden.shape:
                raise RuntimeError(
                    f"block {stored_index}->{logical_index} returned {tuple(output.shape)}"
                )
        finally:
            del runtime

        completed = stored_index + 1
        if self.trim_enabled and (completed % self.trim_block_interval == 0 or stored_index == 46):
            memory = trim_process_working_set()
            before = memory["before_bytes"]
            after = memory["after_bytes"]
            print(
                json.dumps(
                    {
                        "event": "trim",
                        "block": f"{completed}/47",
                        "working_set": "PASS" if memory["trimmed"] else "SKIP",
                        "ram_before_mib": None if before is None else round(before / 1048576),
                        "ram_after_mib": None if after is None else round(after / 1048576),
                    },
                    separators=(",", ":"),
                ),
                flush=True,
            )
        return output
