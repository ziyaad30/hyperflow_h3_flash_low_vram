#!/usr/bin/env python3
"""Stage 76: validate block-10 factorised SwiGLU MLP composition from real GGUF tensors."""
from __future__ import annotations
import json, time
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F
from gguf import GGUFReader
from gguf.quants import dequantize

GGUF_PATH = Path(r"C:\Users\User\PycharmProjects\pythonProject\models\diffusion_models\minimax_h3_fl2va_hyperflow_flash_14b-Q4_K_M.gguf")
TOKENS = 256
HIDDEN, INNER, RANK = 5376, 14336, 512

def emit(v):
    print(json.dumps(v, separators=(",", ":"), ensure_ascii=False))

def load_factor(reader, prefix, rank, out_features, in_features, qtype):
    def get(suffix, shape):
        name = prefix + suffix
        t = next((x for x in reader.tensors if str(x.name) == name), None)
        if t is None:
            raise KeyError(name)
        kind = getattr(t.tensor_type, "name", str(t.tensor_type))
        if kind != qtype:
            raise ValueError(f"{name}: quant={kind}, expected={qtype}")
        raw = np.ascontiguousarray(np.asarray(t.data, dtype=np.uint8).reshape(shape[0], -1))
        block_bytes = 144 if qtype == "Q4_K" else 210
        expected = shape[0] * (shape[1] // 256) * block_bytes
        if raw.nbytes != expected:
            raise ValueError(f"{name}: bytes={raw.nbytes}, expected={expected}")
        w = dequantize(raw, t.tensor_type).astype(np.float32, copy=False)
        if tuple(w.shape) != shape:
            raise ValueError(f"{name}: decoded={w.shape}, expected={shape}")
        return torch.from_numpy(w.copy()).to("cuda")
    return get("down.weight", (rank, in_features)), get("up.weight", (out_features, rank))

def main():
    try:
        if not torch.cuda.is_available():
            emit({"status":"unavailable","reason":"cuda_unavailable"}); return 2
        reader = GGUFReader(str(GGUF_PATH), mode="r")
        torch.manual_seed(7654)
        x = torch.randn((TOKENS, HIDDEN), dtype=torch.float32, device="cuda")
        # HyperFlow/Diffusers FeedForward(SwiGLU): packed fc1 output is [value, gate].
        fc1_down, fc1_up = load_factor(reader, "blocks.10.mlp.fc1.", RANK, 2*INNER, HIDDEN, "Q4_K")
        fc2_down, fc2_up = load_factor(reader, "blocks.10.mlp.fc2.", RANK, HIDDEN, INNER, "Q6_K")
        torch.cuda.synchronize()
        start = time.perf_counter()
        rank1 = F.linear(x, fc1_down)
        packed = F.linear(rank1, fc1_up)
        value, gate = packed.chunk(2, dim=-1)
        activated = F.silu(gate) * value
        rank2 = F.linear(activated, fc2_down)
        output = F.linear(rank2, fc2_up)
        torch.cuda.synchronize()
        elapsed = time.perf_counter() - start
        ok = (packed.shape == (TOKENS, 2*INNER) and activated.shape == (TOKENS, INNER)
              and output.shape == (TOKENS, HIDDEN) and bool(torch.isfinite(output).all().item()))
        emit({"status":"ok" if ok else "invalid","block":10,"tokens":TOKENS,
              "path":"fc1_down_q4k>fc1_up_q4k>split_value_gate>silu_gate_mul_value>fc2_down_q6k>fc2_up_q6k",
              "shapes":{"fc1_rank":list(rank1.shape),"fc1_packed":list(packed.shape),
                        "swiglu":list(activated.shape),"fc2_rank":list(rank2.shape),"output":list(output.shape)},
              "finite":bool(torch.isfinite(output).all().item()),
              "elapsed_seconds":round(elapsed,4),
              "peak_vram_mb":round(torch.cuda.max_memory_allocated()/1048576,2)})
        return 0 if ok else 3
    except Exception as exc:
        emit({"status":"error","stage":"block10_swiglu","error":type(exc).__name__,
              "message":str(exc)[-220:].replace("\n"," ")})
        return 1

if __name__ == "__main__":
    raise SystemExit(main())
