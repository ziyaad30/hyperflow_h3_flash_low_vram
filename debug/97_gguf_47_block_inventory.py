#!/usr/bin/env python3
"""Stage 97: inspect all 47 real GGUF transformer blocks and dispatch layouts."""
from __future__ import annotations
import json
from pathlib import Path
from collections import Counter
from gguf import GGUFReader
from runtime.h3_block_loader import H3BlockDispatch

GGUF_PATH=Path(r"C:\\Users\\User\\PycharmProjects\\pythonProject\\models\\diffusion_models\\minimax_h3_fl2va_hyperflow_flash_14b-Q4_K_M.gguf")
def emit(x): print(json.dumps(x,separators=(",",":")))
def main():
    try:
        reader=GGUFReader(str(GGUF_PATH),mode="r")
        tensors={str(t.name):t for t in reader.tensors}
        found=sorted({int(name.split(".")[1]) for name in tensors if name.startswith("blocks.") and name.split(".")[1].isdigit()})
        if found!=list(range(47)):
            emit({"status":"invalid","found_count":len(found),"first":found[:4],"last":found[-4:]}); return 3
        counts=Counter()
        details=[]
        for i in found:
            d=H3BlockDispatch(tensors,i)
            desc=d.describe()
            layout="/".join((desc["qkv"],desc["out"],desc["fc1"],desc["fc2"]))
            counts[layout]+=1
            details.append({"block":i,"layout":layout,"ranks":desc.get("ranks",{})})
        emit({"status":"ok","blocks":len(found),"index_range":[found[0],found[-1]],"layout_counts":dict(counts),"details":details})
        return 0
    except Exception as exc:
        emit({"status":"error","type":type(exc).__name__,"message":str(exc)[-180:]}); return 1
if __name__=="__main__": raise SystemExit(main())
