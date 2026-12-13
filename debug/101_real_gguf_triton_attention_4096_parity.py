#!/usr/bin/env python3
"""Stage 101: 4096-token real GGUF block parity, SDPA vs Triton attention."""
from __future__ import annotations
import gc,json,time
from pathlib import Path
import torch
from gguf import GGUFReader
from engine.transformer_block import BlockInputs,hyperflow_two_time_embedding
from runtime.h3_transformer_runtime import H3BlockRuntime,build_3axis_rope

GGUF_PATH=Path(r"C:\Users\User\PycharmProjects\pythonProject\models\diffusion_models\minimax_h3_fl2va_hyperflow_flash_14b-Q4_K_M.gguf")
BLOCK=10
TOKENS=4096

def emit(x): print(json.dumps(x,separators=(",",":")))

def main():
    try:
        if not torch.cuda.is_available():
            emit({"status":"unavailable","reason":"cuda"}); return 2
        reader=GGUFReader(str(GGUF_PATH),mode="r")
        tensors={str(t.name):t for t in reader.tensors}
        device=torch.device("cuda")
        torch.manual_seed(10101)
        pairs=2
        et=torch.randn((pairs,16),device=device); er=torch.randn((pairs,16),device=device)
        temb=hyperflow_two_time_embedding(et,er,0.25)
        hidden=torch.randn((TOKENS,5376),device=device)
        indices=torch.arange(TOKENS,device=device,dtype=torch.long)%(pairs*3)
        pos=torch.stack((torch.arange(TOKENS,device=device),
                         torch.arange(TOKENS,device=device)%3,
                         torch.arange(TOKENS,device=device)%2),dim=1)
        cos,sin=build_3axis_rope(pos)
        inputs=BlockInputs(hidden,temb,indices,cos,sin)
        started=time.perf_counter()
        torch.cuda.reset_peak_memory_stats()
        ref_runtime=H3BlockRuntime(tensors,BLOCK,device,attention_backend="sdpa")
        ref=ref_runtime(inputs); torch.cuda.synchronize()
        ref_peak=torch.cuda.max_memory_allocated()
        del ref_runtime; gc.collect(); torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        tri_runtime=H3BlockRuntime(tensors,BLOCK,device,attention_backend="triton")
        got=tri_runtime(inputs); torch.cuda.synchronize()
        tri_peak=torch.cuda.max_memory_allocated()
        diff=(got-ref).abs()
        ref_rms=float(ref.float().square().mean().sqrt().item())
        rmse=float(diff.float().square().mean().sqrt().item())
        emit({"status":"ok","block":BLOCK,"tokens":TOKENS,
              "backend":"triton_online_softmax_bq4_bk16",
              "output_shape":list(got.shape),"dtype":str(got.dtype),
              "finite":bool(torch.isfinite(got).all().item()),
              "max_abs_error":float(diff.max().item()),"rmse":rmse,
              "reference_rms":ref_rms,
              "normalized_rmse":rmse/max(ref_rms,1e-12),
              "sdpa_peak_vram_mb":round(ref_peak/1048576,2),
              "triton_peak_vram_mb":round(tri_peak/1048576,2),
              "elapsed_seconds":round(time.perf_counter()-started,3)})
        return 0
    except Exception as exc:
        emit({"status":"error","type":type(exc).__name__,"message":str(exc)[-180:]})
        return 1

if __name__=="__main__": raise SystemExit(main())
