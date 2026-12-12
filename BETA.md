# Beta Status

## Current stage
**Stage 5 — reference linear/matmul orientation test**

Stages 0–4 diagnostics have passed. Stage 5 CPU test is pushed and awaiting the local IDE result.

## Confirmed environment
- Python 3.12.12; PyTorch 2.9.0+cu126; Triton 3.2.0; safetensors 0.8.0; gguf installed.
- NVIDIA GTX 1650, 4 GiB VRAM, SM75; CUDA 12.6.

## Confirmed checkpoint layout
- GGUF is 8.43 GiB with 647 tensors and 47 blocks (0–46).
- Overall types: BF16 296, F32 19, Q4_K 247, Q6_K 85.
- Metadata keys: `GGUF.version`, `GGUF.tensor_count`, `GGUF.kv_count`.
- Attention: Q4_K 182, Q6_K 14, BF16 94. MLP: Q6_K 69, Q4_K 59. AdaLN and norms are BF16.
- Factorised Q/K/V/output and MLP projections are present; ranks/shapes vary by projection.

## Quant decode findings
- Installed reference API: `gguf.quants.dequantize(data, qtype)`.
- Q4_K sample `blocks.10.attn.k_proj.down.weight`: GGUF shape [5376,256], packed uint8 [256,3024], decoded float32 [256,5376], 1,376,256 values, all finite; 0.017 s.
- Q6_K sample `blocks.0.attn.out_proj.weight`: GGUF shape [7168,5376], packed uint8 [5376,5880], decoded float32 [5376,7168], 38,535,168 values, all finite; 0.319 s.
- Decoded array orientation is reversed from the GGUF shape and matches PyTorch linear weight orientation [out_features,in_features] for these examples.
- Reference decoding passed; no custom decoder or GPU kernel has been validated yet.

## Current diagnostic
- `debug/05_quant_reference_matmul.py` — pushed; awaiting IDE run.
- Deterministic CPU inputs compare NumPy `x @ W.T` against PyTorch `F.linear(x,W)`, checking orientation, shapes and numerical agreement for both quant types.
- Both paths use the trusted GGUF-decoded weights. This validates the linear reference/orientation, not an independent quant decoder.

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
- 2026-12-13: Stage 3 quant API and packed-buffer probe passed.
- 2026-12-13: Stage 4 CPU Q4_K/Q6_K decode passed.
- 2026-12-13: Stage 5 CPU reference linear/orientation test pushed; awaiting result.