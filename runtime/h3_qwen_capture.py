"""Capture the custom llama-cpp Qwen3-VL block-24 hidden states."""
from __future__ import annotations

import ctypes
import gc
from pathlib import Path

import numpy as np
import torch


class H3QwenBlock24Capture:
    """Use the user's custom llama_get_layer_output binding; return CPU [tokens,2560]."""

    def __init__(
        self,
        model_path: str | Path,
        *,
        context: int = 512,
        batch: int = 512,
        gpu_layers: int = -1,
        add_bos: bool = True,
    ):
        self.model_path = Path(model_path)
        self.context = int(context)
        self.batch = int(batch)
        self.gpu_layers = int(gpu_layers)
        self.add_bos = bool(add_bos)
        if not self.model_path.is_file():
            raise FileNotFoundError(f"Qwen3-VL GGUF not found: {self.model_path}")

    @torch.no_grad()
    def __call__(self, prompt: str) -> torch.Tensor:
        if not isinstance(prompt, str) or not prompt.strip():
            raise ValueError("prompt must be a non-empty string")
        from llama_cpp import Llama
        import llama_cpp.llama_cpp as llama_binding

        capture = getattr(llama_binding, "llama_get_layer_output", None)
        if capture is None:
            raise RuntimeError(
                "The installed llama-cpp-python build lacks the custom "
                "llama_get_layer_output binding required for H3 block-24 capture"
            )
        llm = Llama(
            model_path=str(self.model_path),
            n_ctx=self.context,
            n_batch=self.batch,
            n_gpu_layers=self.gpu_layers,
            verbose=False,
        )
        try:
            tokens = llm.tokenize(prompt.encode("utf-8"), add_bos=self.add_bos)
            if not 0 < len(tokens) <= self.context:
                raise ValueError(
                    f"Qwen prompt token count {len(tokens)} is outside context {self.context}"
                )
            llm.eval(tokens)
            token_count = ctypes.c_int32(0)
            embedding_width = ctypes.c_int32(0)
            pointer = capture(
                llm._ctx.ctx,
                ctypes.byref(token_count),
                ctypes.byref(embedding_width),
            )
            if not pointer:
                raise RuntimeError("llama_get_layer_output returned NULL")
            if token_count.value != len(tokens):
                raise RuntimeError(
                    f"Qwen captured {token_count.value} tokens; expected {len(tokens)}"
                )
            if embedding_width.value != 2560:
                raise RuntimeError(
                    f"Qwen block-24 width {embedding_width.value}; expected 2560"
                )
            count = token_count.value * embedding_width.value
            raw = ctypes.cast(
                pointer, ctypes.POINTER(ctypes.c_float * count)
            ).contents
            hidden = np.fromiter(raw, dtype=np.float32, count=count)
            hidden = hidden.reshape(token_count.value, embedding_width.value).copy()
            result = torch.from_numpy(hidden)
            if not torch.isfinite(result).all():
                raise FloatingPointError("Qwen block-24 capture returned non-finite values")
            return result
        finally:
            llm.close()
            del llm
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
