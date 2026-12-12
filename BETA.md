# Beta Status

## Current stage
**Stage 6 — Q6_K decoder correction and parity rerun**

Q4_K custom decoding passed exactly. The first Q6_K comparison exposed a scale-index offset bug in the second 128-value half of each 256-value block. The correction is pushed and awaiting rerun.

## Confirmed environment
- Python 3.12.12; PyTorch 2.9.0+cu126; Triton 3.2.0; safetensors 0.8.0; gguf installed.
- NVIDIA GTX 1650, 4 GiB VRAM, SM75; CUDA 12.6.

## Confirmed checkpoint layout
- GGUF is 8.43 GiB with 647 tensors and 47 blocks (0–46).
- Overall types: BF16 296, F32 19, Q4_K 247, Q6_K 85.
- Attention: Q4_K 182, Q6_K 14, BF16 94. MLP: Q6_K 69, Q4_K 59. AdaLN and norms are BF16.
- Factorised Q/K/V/output and MLP projections are present; ranks/shapes vary by projection.

## Quantization validation
- GGUF reference decoding passed for real Q4_K/Q6_K tensors with exact element counts and finite float32 values.
- Stage 5 CPU NumPy matmul vs PyTorch `F.linear` passed: Q4_K max absolute error 1.073e-6; Q6_K 6.676e-6.
- Stage 6 custom Q4_K decoder matches reference exactly: max absolute error 0, RMSE 0.
- Initial custom Q6_K decoder mismatch: max absolute error 2.23695, RMSE 0.08294. Root cause: second 128-value half reused the first half's scale indices.
- Fix now uses a scale base offset of 8 for the second 128-value half. Corrected Q6_K test is awaiting rerun.

## Current diagnostic
- `debug/06_custom_quant_decode.py` — corrected and pushed; awaiting rerun.
- CPU-only full-tensor comparison against GGUF reference; no GPU or disk writes.
- Do not advance to GPU kernels until Q6_K parity passes.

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
- 2026-12-13: Stages 0–5 passed.
- 2026-12-13: Stage 6 Q4_K exact parity passed; initial Q6_K failed due to scale-group offset; fix pushed, awaiting rerun.