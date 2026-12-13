#!/usr/bin/env python3
"""Stage 99: sequentially stream all 47 GGUF blocks through CUDA one at a time."""
from __future__ import annotations
import gc,json,time
from pathlib import Path
import torch
from gguf import GGUFReader
from engine.transformer_block import BlockInputs,hyperflow_two_time_embedding
from runtime.h3_transformer_runtime import H3BlockRuntime,build_3axis_rope

GGUF_PATH=Path(r"C:\\Users\\User\\PycharmProjects\\pythonProject\\models\\diffusion_models\\minimax_h3_fl2va_hyperflow_flash_14b-Q4_K_M.gguf")
def emit(x): print(json.dumps(x,separators=(",",":")))
def main():
    try:
        if not torch.cuda.is_available():
            emit({"status":"unavailable","reason":"cuda"}); return 2
        reader=GGUFReader(str(GGUF_PATH),mode="r")
        tensors={str(t.name):t for t in reader.tensors}
        found=sorted({int(n.split(".")[1]) for n in tensors if n.startswith("blocks.") and n.split(".")[1].isdigit()})
        if found!=list(range(47)):
            emit({"status":"invalid","block_count":len(found),"indices":found[:4]+found[-4:]}); return 3
        torch.manual_seed(9901); device=torch.device("cuda")
        tokens,pairs=6,2
        et=torch.randn((pairs,16),device=device); er=torch.randn((pairs,16),device=device)
        temb=hyperflow_two_time_embedding(et,er,0.25)
        hidden=torch.randn((tokens,5376),device=device)
        indices=torch.arange(tokens,device=device,dtype=torch.long)
        pos=torch.stack((torch.arange(tokens,device=device),torch.arange(tokens,device=device)%3,torch.arange(tokens,device=device)%2),dim=1)
        cos,sin=build_3axis_rope(pos)
        torch.cuda.reset_peak_memory_stats(); started=time.perf_counter()
        peak=0; completed=0
        for i in found:
            runtime=H3BlockRuntime(tensors,i,device)
            hidden=runtime(BlockInputs(hidden,temb,indices,cos,sin))
            torch.cuda.synchronize()
            if hidden.shape!=(tokens,5376) or not bool(torch.isfinite(hidden).all().item()):
                emit({"status":"invalid","failed_block":i,"completed":completed}); return 4
            peak=max(peak,torch.cuda.max_memory_allocated())
            del runtime
            gc.collect(); torch.cuda.empty_cache()
            completed+=1
        emit({"status":"ok","checkpoint_blocks":completed,"index_range":[0,46],"output_shape":list(hidden.shape),"finite":bool(torch.isfinite(hidden).all().item()),"elapsed_seconds":round(time.perf_counter()-started,3),"peak_vram_mb":round(peak/1048576,2)})
        return 0
    except Exception as exc:
        emit({"status":"error","type":type(exc).__name__,"message":str(exc)[-180:]}); return 1
if __name__=="__main__": raise SystemExit(main())
