# Beta Status

## Current stage
**Stage 2 — GGUF layout and metadata inventory**

Stage 0 environment test passed. Stage 1 GGUF inventory passed. Stage 2 diagnostic has been pushed and is awaiting its compact result.

## Confirmed environment
- Python 3.12.12; PyTorch 2.9.0+cu126; Triton 3.2.0; safetensors 0.8.0; gguf installed.
- NVIDIA GTX 1650, 4 GiB VRAM, SM75; CUDA 12.6.

## Stage 1 — completed GGUF inventory
- GGUF: `minimax_h3_fl2va_hyperflow_flash_14b-Q4_K_M.gguf`, 8.43 GiB.
- 647 tensors; 47 blocks (0–46).
- Types: BF16 296, F32 19, Q4_K 247, Q6_K 85.
- Confirmed QKV [5376,21504], FC1 [5376,28672], FC2 [14336,5376].
- AdaLN includes rank-16 projection [16,96768]. Factorised MLP weights confirmed.
- Initial metadata filter returned empty; actual metadata keys still need inspection.

## Stage 2 — pushed diagnostic
- Script: `debug/02_gguf_layout.py`.
- Uses the canonical local checkpoint path automatically; no arguments or terminal commands.
- Emits one compact JSON line with metadata key names, tensor roots/families, quantization by family, and at most 10 factorised examples.
- Read-only; no GPU loading and no diagnostic file writes.
- Status: **pushed, awaiting user-side IDE run and result**.

## Mandatory assistant workflow rules
- **AUTOMATICALLY PROCEED:** After each test result, analyse it and push the next logical test without waiting for the user to say 'next' or 'proceed'.
- **NO COMMAND-LINE INSTRUCTIONS:** Never ask the user to run or type terminal/PowerShell/CMD commands. Scripts must use saved paths/settings and fit the IDE workflow.
- **COMPACT OUTPUT ONLY:** Single-line JSON by default; bounded samples; no long logs, full manifests, or huge tracebacks.
- **PUSH PROMPTLY:** Commit routine fixes and next tests without asking permission.
- **NO FALSE CLAIMS:** Distinguish pushed/awaiting execution from actually passed.
- **STAGED VALIDATION:** Do not jump ahead before validating checkpoint layout, tensor mapping, quant decoding, and numerical correctness.
- **KEEP DOCS CURRENT:** Update NOTES.md and BETA.md when findings or stage status change.
- **RESPECT TECHNICAL CONSTRAINTS:** Standalone implementation; no ComfyUI/Diffusers/HyperFlow runtime dependencies; prefer Triton; no .pt or intermediate latent writes; no hard-coded step cap (reject zero only).

## Test log
- 2026-12-13: Stage 0 environment diagnostic passed.
- 2026-12-13: Stage 1 GGUF inventory passed; findings recorded above and in NOTES.md.
- 2026-12-13: Stage 2 layout/metadata diagnostic pushed; awaiting result.