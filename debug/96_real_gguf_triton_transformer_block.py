#!/usr/bin/env python3
"""Stage 96: real GGUF single-block forward with Triton projection backend."""
from __future__ import annotations
import json, time
from pathlib import Path
import torch
from gguf import GGUFReader

from engine.transformer_block import BlockInputs, hyperflow_two_time_embedding
from runtime.h3_transformer_runtime import H3BlockRuntime, build_3axis_rope

GGUF_PATH = Path(r"C:\Users\User\PycharmProjects\pythonProject\models\diffusion_models\minimax_h3_fl2va_hyperflow_flash_14b-Q4_K_M.gguf")
BLOCK_INDEX = 10

def emit(x):
    print(json.dumps(x, separators=(",", ":")))

def main():
    try:
        if not torch.cuda.is_available():
            emit({"status":"unavailable","reason":"cuda"}); return 2
        reader = GGUFReader(str(GGUF_PATH), mode="r")
        tensors = {str(t.name): t for t in reader.tensors}
        torch.manual_seed(9601)
        device = torch.device("cuda")
        runtime = H3BlockRuntime(tensors, BLOCK_INDEX, device)
        tokens, time_pairs = 6, 2
        et = torch.randn((time_pairs,16),device=device,dtype=torch.float32)
        er = torch.randn((time_pairs,16),device=device,dtype=torch.float32)
        temb = hyperflow_two_time_embedding(et,er,0.25)
        hidden = torch.randn((tokens,5376),device=device,dtype=torch.float32)
        # Each timestep pair contributes video/audio/text rows in the packed sequence.
        adaln_indices = torch.arange(tokens,device=device,dtype=torch.long)
        positions = torch.stack((
            torch.arange(tokens,device=device),
            torch.arange(tokens,device=device) % 3,
            torch.arange(tokens,device=device) % 2,
        ),dim=1)
        cos,sin = build_3axis_rope(positions)
        inputs = BlockInputs(hidden,temb,adaln_indices,cos,sin)
        torch.cuda.reset_peak_memory_stats()
        started = time.perf_counter()
        output = runtime(inputs)
        torch.cuda.synchronize()
        finite = bool(torch.isfinite(output).all().item())
        emit({"status":"ok" if output.shape==hidden.shape and finite else "invalid",
              "block":BLOCK_INDEX,"layout":runtime.describe(),"tokens":tokens,
              "time_pairs":time_pairs,"adaln_indices":[0,1,2,3,4,5],
              "output_shape":list(output.shape),"finite":finite,
              "elapsed_seconds":round(time.perf_counter()-started,3),
              "peak_vram_mb":round(torch.cuda.max_memory_allocated()/1048576,2)})
        return 0 if finite and output.shape==hidden.shape else 3
    except Exception as exc:
        emit({"status":"error","type":type(exc).__name__,"message":str(exc)[-180:]})
        return 1

if __name__ == "__main__":
    raise SystemExit(main())
