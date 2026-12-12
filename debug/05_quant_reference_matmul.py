#!/usr/bin/env python3
"""Stage 5: validate GGUF decode orientation and CPU matmul against PyTorch."""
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
        import torch
        import torch.nn.functional as F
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
            w_np = dequantize(t.data, t.tensor_type)
            # GGUF logical shape is reversed relative to NumPy's decoded matrix.
            expected_shape = tuple(int(v) for v in reversed(t.shape))
            if tuple(w_np.shape) != expected_shape:
                results[qname] = {'status':'shape_mismatch','decoded':list(w_np.shape),'expected':list(expected_shape)}
                continue
            # Deterministic small inputs; keep all computation on CPU.
            rows, cols = w_np.shape
            x_np = np.linspace(-0.75, 0.75, num=3 * cols, dtype=np.float32).reshape(3, cols)
            start = time.perf_counter()
            y_np = x_np @ w_np.T
            np_seconds = time.perf_counter() - start
            w_t = torch.from_numpy(w_np.copy())
            x_t = torch.from_numpy(x_np)
            start = time.perf_counter()
            y_t = F.linear(x_t, w_t)
            torch_seconds = time.perf_counter() - start
            diff = np.abs(y_np - y_t.numpy())
            scale = max(float(np.max(np.abs(y_np))), 1.0e-12)
            max_abs = float(diff.max())
            max_rel = float((diff / np.maximum(np.abs(y_np), 1.0e-6)).max())
            results[qname] = {
                'status':'ok' if np.allclose(y_np, y_t.numpy(), rtol=2e-4, atol=2e-4) else 'mismatch',
                'weight_shape':list(w_np.shape),'input_shape':list(x_np.shape),
                'output_shape':list(y_np.shape),'max_abs_error':max_abs,
                'max_rel_error':max_rel,'max_abs_output':float(np.max(np.abs(y_np))),
                'numpy_seconds':round(np_seconds,4),'torch_seconds':round(torch_seconds,4)
            }
            del w_np, w_t, x_np, x_t, y_np, y_t, diff
        except Exception as exc:
            results[qname] = {'status':'error','error':type(exc).__name__}
    overall = 'ok' if all(v.get('status') == 'ok' for v in results.values()) else 'failed'
    emit({'status':overall,'device':'cpu','results':results})
    return 0 if overall == 'ok' else 4

if __name__ == '__main__': raise SystemExit(main())