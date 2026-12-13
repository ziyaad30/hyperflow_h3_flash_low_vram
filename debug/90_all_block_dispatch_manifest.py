#!/usr/bin/env python3
"""Stage 90: derive a complete per-block projection dispatch manifest from GGUF tensor presence."""
from __future__ import annotations
import json
from pathlib import Path
from gguf import GGUFReader

GGUF_PATH=Path(r"C:\\Users\\User\\PycharmProjects\\pythonProject\\models\\diffusion_models\\minimax_h3_fl2va_hyperflow_flash_14b-Q4_K_M.gguf")
PROJECTIONS=("attn.q_proj","attn.k_proj","attn.v_proj","attn.qkv_proj","attn.out_proj","mlp.fc1","mlp.fc2")
SHARED=("adaln_proj.linear.weight","adaln_proj.linear.bias","norm1.weight","norm2.weight","attn.q_norm.weight","attn.k_norm.weight")

def emit(x): print(json.dumps(x,separators=(",",":")))
def main():
    try:
        reader=GGUFReader(str(GGUF_PATH),mode="r")
        ts={str(t.name):t for t in reader.tensors}
        indices=sorted({int(n.split(".")[1]) for n in ts if n.startswith("blocks.") and len(n.split("."))>2 and n.split(".")[1].isdigit()})
        rows=[]; layouts={}
        for i in indices:
            p=f"blocks.{i}."
            present={k for k in PROJECTIONS if p+k+".weight" in ts}
            modes={}
            if "attn.qkv_proj" in present: modes["qkv"]="fused"
            elif all("attn."+k+"_proj" in present for k in ("q","k","v")): modes["qkv"]="factorized"
            else: modes["qkv"]="incomplete"
            for key,name in (("out","attn.out_proj"),("fc1","mlp.fc1"),("fc2","mlp.fc2")):
                if name+".down.weight" in ts and name+".up.weight" in ts:
                    modes[key]="factorized"
                    modes[key+"_rank"]=int(ts[p+name+".down.weight"].shape[0])
                    modes[key+"_quant"]=getattr(ts[p+name+".down.weight"].tensor_type,"name",str(ts[p+name+".down.weight"].tensor_type))
                elif name+".weight" in ts:
                    modes[key]="dense"
                    modes[key+"_quant"]=getattr(ts[p+name+".weight"].tensor_type,"name",str(ts[p+name+".weight"].tensor_type))
                else: modes[key]="missing"
            for key in ("q","k","v"):
                name="attn."+key+"_proj"
                if name+".down.weight" in ts:
                    modes[key+"_rank"]=int(ts[p+name+".down.weight"].shape[0])
                    modes[key+"_quant"]=getattr(ts[p+name+".down.weight"].tensor_type,"name",str(ts[p+name+".down.weight"].tensor_type))
            missing=[x for x in SHARED if p+x not in ts]
            layout="/".join((modes["qkv"],modes["out"],modes["fc1"],modes["fc2"]))
            layouts[layout]=layouts.get(layout,0)+1
            rows.append({"block":i,"layout":layout,"qkv_quant":getattr(ts[p+("attn.qkv_proj.weight" if modes["qkv"]=="fused" else "attn.q_proj.down.weight")].tensor_type,"name","?") if modes["qkv"]!="incomplete" else "?","ranks":{k:v for k,v in modes.items() if k.endswith("_rank")},"missing_shared":missing})
        ok=(len(indices)==47 and indices==list(range(47)) and all(not r["missing_shared"] and "missing" not in r["layout"] and "incomplete" not in r["layout"] for r in rows))
        emit({"status":"ok" if ok else "invalid","blocks":len(indices),"layout_counts":layouts,"dispatch":rows})
        return 0 if ok else 2
    except Exception as e:
        emit({"status":"error","error":type(e).__name__,"message":str(e)[-160:]})
        return 1
if __name__=="__main__": raise SystemExit(main())
