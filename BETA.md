# Beta Status

## Current stage
**Stage 3 — GGUF quantized buffer/API probe**

Stage 0 environment, Stage 1 checkpoint inventory and Stage 2 tensor layout checks have passed. Stage 3 probe is pushed and awaiting the compact local result.

## Confirmed environment
- Python 3.12.12; PyTorch 2.9.0+cu126; Triton 3.2.0; safetensors 0.8.0; gguf installed.
- NVIDIA GTX 1650, 4 GiB VRAM, SM75; CUDA 12.6.

## Completed checkpoint findings
- GGUF is 8.43 GiB with 647 tensors and 47 blocks (0–46).
- Types overall: BF16 296, F32 19, Q4_K 247, Q6_K 85.
- Metadata has exactly three keys: `GGUF.version`, `GGUF.tensor_count`, `GGUF.kv_count`.
- Attention: Q4_K 182, Q6_K 14, BF16 94. MLP: Q6_K 69, Q4_K 59. AdaLN and both norms are BF16.
- Factorised Q/K/V/output and MLP projections are present; ranks/shapes vary by projection.
- Non-block modules include token_refiner, final_layer, endpoint_time_embedder, time_embedder, patch projections, condition_proj, rope and HyperFlow schedule/gate tensors.

## Current diagnostic
- `debug/03_quant_api_probe.py` — pushed; awaiting user-side IDE run.
- It probes installed `gguf.quants` callable/API signatures and reads one raw packed Q4_K plus Q6_K tensor buffer. It does not decode weights or use the GPU.
- Output is a single compact JSON line.

## Mandatory assistant workflow rules
- **AUTOMATICALLY PROCEED:** Analyse each supplied test result and push the next logical test without waiting for the user to say NEXT or proceed.
- **NO COMMAND-LINE INSTRUCTIONS:** Never ask the user to type/run terminal, PowerShell or CMD commands. Scripts use saved paths/settings and the IDE workflow.
- **COMPACT OUTPUT ONLY:** One-line JSON by default; bounded samples; no huge logs, full manifests or long tracebacks.
- **PUSH PROMPTLY:** Commit routine next tests and fixes without asking permission.
- **NO FALSE CLAIMS:** Clearly distinguish pushed/awaiting execution from passed.
- **STAGED VALIDATION:** Validate checkpoint layout, tensor mapping, quant decoding and numerical correctness before progressing.
- **KEEP DOCS CURRENT:** Update NOTES.md and BETA.md as findings/stages change.
- **TECHNICAL CONSTRAINTS:** Standalone; no ComfyUI/Diffusers/HyperFlow runtime dependencies; prefer Triton; no .pt/intermediate latent writes; no hard-coded inference-step cap (reject zero only).

## Test log
- 2026-12-13: Stage 0 environment diagnostic passed.
- 2026-12-13: Stage 1 GGUF inventory passed.
- 2026-12-13: Stage 2 metadata/layout diagnostic passed.
- 2026-12-13: Stage 3 quant API/buffer probe pushed; awaiting result.