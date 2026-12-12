# Beta Status

## Current stage
**Stage 6 — independent CPU Q4_K/Q6_K decoder validation**

Stages 0–5 diagnostics have passed. Stage 6 custom decoder comparison is pushed and awaiting the local IDE result.

## Confirmed environment
- Python 3.12.12; PyTorch 2.9.0+cu126; Triton 3.2.0; safetensors 0.8.0; gguf installed.
- NVIDIA GTX 1650, 4 GiB VRAM, SM75; CUDA 12.6.

## Confirmed checkpoint layout
- GGUF is 8.43 GiB with 647 tensors and 47 blocks (0–46).
- Overall types: BF16 296, F32 19, Q4_K 247, Q6_K 85.
- Metadata keys: `GGUF.version`, `GGUF.tensor_count`, `GGUF.kv_count`.
- Attention: Q4_K 182, Q6_K 14, BF16 94. MLP: Q6_K 69, Q4_K 59. AdaLN and norms are BF16.
- Factorised Q/K/V/output and MLP projections are present; ranks/shapes vary by projection.

## Quantization validation
- Installed reference API: `gguf.quants.dequantize(data, qtype)`.
- Q4_K and Q6_K real tensors decoded to finite float32 arrays with exact expected element counts.
- Q4_K selected matrix: [256,5376], 1,376,256 values; reference decode 0.017 s.
- Q6_K selected matrix: [5376,7168], 38,535,168 values; reference decode 0.319 s.
- Stage 5 NumPy matmul vs PyTorch `F.linear` passed: Q4_K max absolute error 1.073e-6; Q6_K 6.676e-6.
- Q6_K max relative error 0.00536 is dominated by values near zero; the allclose comparison passed with max absolute error 6.676e-6.

## Current diagnostic
- `debug/06_custom_quant_decode.py` — pushed; awaiting IDE run.
- Implements NumPy Q4_K/Q6_K block decoding independently, then compares every decoded element with the GGUF reference on the same real tensors.
- Reports shape, element count, max absolute error, RMSE, finite checks and runtime. CPU only.
- The custom decoder is not considered validated until this test passes.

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
- 2026-12-13: Stage 4 CPU Q4_K/Q6_K reference decode passed.
- 2026-12-13: Stage 5 CPU reference linear/orientation test passed.
- 2026-12-13: Stage 6 independent CPU Q4_K/Q6_K decoder pushed; awaiting result.