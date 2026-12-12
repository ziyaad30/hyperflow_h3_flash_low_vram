#!/usr/bin/env python3
"""Stage 4: decode one real Q4_K and Q6_K tensor on CPU; bounded read-only test."""
from __future__ import annotations
import json, time
from pathlib import Path

GGUF_PATH = Path(r"C:\Users\User\PycharmProjects\pythonProject\models\diffusion_models\minimax_h3_fl2va_hyperflow_flash_14b-Q4_K_M.gguf")
TARGETS = {
    'Q4_K': 'blocks.10.attn.k_proj.down.weight',
    'Q6_K': 'blocks.0.attn.out_proj.weight',
}

def emit(x): print(json.dumps(x, separators=(',', ':'), ensure_ascii=False))

def main():
    if not GGUF_PATH.is_file():
        emit({'status':'waiting_for_gguf','file':GGUF_PATH.name}); return 2
    try:
        import numpy as np
        from gguf import GGUFReader
        from gguf.quants import dequantize
        reader = GGUFReader(str(GGUF_PATH), mode='r')
    except Exception as exc:
        emit({'status':'error','stage':'import_or_open','error':type(exc).__name__}); return 3
    results = {}
    for qname, target in TARGETS.items():
        t = next((x for x in reader.tensors if str(x.name) == target), None)
        if t is None:
            results[qname] = {'status':'missing_tensor'}; continue
        try:
            start = time.perf_counter()
            decoded = dequantize(t.data, t.tensor_type)
            elapsed = time.perf_counter() - start
            arr = np.asarray(decoded)
            expected = int(np.prod(t.shape, dtype=np.int64))
            results[qname] = {
                'status':'ok' if arr.size == expected and np.isfinite(arr).all() else 'invalid',
                'name':target,'source_shape':[int(v) for v in t.shape],
                'packed_shape':list(t.data.shape),'decoded_shape':list(arr.shape),
                'decoded_dtype':str(arr.dtype),'elements':int(arr.size),
                'expected_elements':expected,'finite':bool(np.isfinite(arr).all()),
                'min':float(arr.min()),'max':float(arr.max()),
                'mean':float(arr.mean()),'std':float(arr.std()),
                'decode_seconds':round(elapsed,3)
            }
            del arr, decoded
        except Exception as exc:
            results[qname] = {'status':'error','name':target,'error':type(exc).__name__}
    overall = 'ok' if all(v.get('status') == 'ok' for v in results.values()) else 'failed'
    emit({'status':overall,'results':results})
    return 0 if overall == 'ok' else 4

if __name__ == '__main__': raise SystemExit(main())