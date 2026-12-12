#!/usr/bin/env python3
"""Stage 44: inspect block-10 factorised attention projection tensor layouts."""
from __future__ import annotations
import json
from pathlib import Path
import numpy as np
from gguf import GGUFReader

GGUF_PATH = Path(r"C:\\Users\\User\\PycharmProjects\\pythonProject\\models\\diffusion_models\\minimax_h3_fl2va_hyperflow_flash_14b-Q4_K_M.gguf")
TARGETS = (
    "blocks.10.attn.q_proj.down.weight", "blocks.10.attn.q_proj.up.weight",
    "blocks.10.attn.k_proj.down.weight", "blocks.10.attn.k_proj.up.weight",
    "blocks.10.attn.v_proj.down.weight", "blocks.10.attn.v_proj.up.weight",
)

def main():
    try:
        reader = GGUFReader(str(GGUF_PATH), mode="r")
        found = {str(t.name): t for t in reader.tensors}
        rows = []
        missing = []
        for name in TARGETS:
            tensor = found.get(name)
            if tensor is None:
                missing.append(name)
                continue
            rows.append({
                "name": name,
                "shape": [int(x) for x in tensor.shape],
                "type": str(tensor.tensor_type),
                "packed_bytes": int(np.asarray(tensor.data).size),
            })
        print(json.dumps({"status":"ok","tensors":rows,"missing":missing},
                         separators=(",",":")))
        return 0
    except Exception as exc:
        print(json.dumps({"status":"error","error":type(exc).__name__,
                          "message":str(exc)[-240:].replace("\\n"," ")},
                         separators=(",",":")))
        return 1

if __name__ == "__main__":
    raise SystemExit(main())
