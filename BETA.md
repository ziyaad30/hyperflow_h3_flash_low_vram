# Beta Status

## Current stage
**Stage 94 — real GGUF single-block transformer runtime (awaiting local validation)**

Stages 6 and 7 passed:
- Independent CPU Q4_K and Q6_K decoders exactly match the GGUF reference on selected real checkpoint tensors (max absolute error 0; RMSE 0).
- Bounded CUDA linear smoke passed on the GTX 1650. Q4_K max error 2.3842e-7; Q6_K 1.5497e-6; peak allocated VRAM 8.27 MiB. This used reference-dequantized sample weights and PyTorch CUDA F.linear; it is not a custom quantized kernel.

Stage 8 passed: Triton 3.2.0 compiled and launched on the GTX 1650 (SM75); 4096 elements, max absolute error 0.0. Stage 9 passed: the Triton Q4_K decoder exactly matched the GGUF reference on 32 real blocks (8,192 values), max error 0 and RMSE 0, using 0.13 MiB peak allocated VRAM. Stage 10 passed: Triton Q6_K decoder exactly matched the GGUF reference on 32 real blocks (8,192 values), max error 0, RMSE 0, peak allocated VRAM 0.13 MiB. Stage 11 passed: `debug/11_triton_q4k_fused_gemm.py` fused Q4_K block decoding directly into a Triton GEMM on the GTX 1650 (SM75), using 4 tokens × 5,376 input features × 16 output rows from a real checkpoint tensor. Against GGUF dequantization + PyTorch `F.linear`, max absolute error was 3.5763e-7 and RMSE 1.2725e-7 (tolerance 2e-4); peak allocated VRAM was 0.13 MiB and measured kernel time was 0.344327 s (first-call timing, not steady-state benchmark). The original 3D broadcast was replaced with a per-output-row reduction to satisfy Triton 3.2.0 shape constraints. Stage 12 passed: fused Q6_K decode+GEMM on GTX 1650 (SM75), 4 tokens × 7,168 input features × 16 output rows; max absolute error 5.7220e-6, RMSE 1.8804e-6, kernel time 0.311581 s (first-call), peak allocated VRAM 0.20 MiB. Both Q4_K and Q6_K fused prototypes now pass bounded parity. Stage 13 passed both formats at 128 output rows and 4 tokens. Q4_K max abs error 1.1027e-6, RMSE 3.2420e-7, median warmed launch 95 µs, peak allocated VRAM 0.45 MiB. Q6_K max abs error 9.5367e-6, RMSE 2.1265e-6, median warmed launch 130 µs, peak VRAM 0.83 MiB. Stage 14 passed at 64 tokens. Stage 15 passed at 64 tokens with all 256 Q4_K output rows and 512 Q6_K output rows; Stage 16 now tests all 5,376 Q6_K output rows.

## Reusable Krea 2 reference
Canonical Krea 2 reference: https://github.com/ziyaad30/Krea-2-LowVRAM. Refer to this exact repository periodically for proven memory-saving, loading, and optimization patterns. Adapt relevant lessons to H3 rather than copying blindly; this project remains standalone and must not acquire a runtime dependency on Krea 2.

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
- Stage 5 CPU NumPy matmul vs PyTorch F.linear passed: Q4_K max absolute error 1.073e-6; Q6_K 6.676e-6.
- Stage 6 independent Q4_K and Q6_K decoders both match reference exactly: max absolute error 0; RMSE 0 for each tested full matrix.

## Current diagnostics
- debug/06_custom_quant_decode.py — passed exact CPU parity for both quant formats.
- debug/07_cuda_linear_smoke.py — passed; bounded CUDA baseline only.
- Stage 7 is a bounded CUDA baseline only. Stages 9 and 10 validate custom Triton Q4_K and Q6_K block decoders exactly on bounded real-checkpoint samples. Stages 11 and 12 validate bounded Q4_K and Q6_K fused quantized GEMM respectively; 128-row slices and warmed small-batch performance now pass; 64-token scaling and the full selected Q4_K output projection pass; the complete Q6_K projection passed at 64 tokens; Stage 17 passed for both selected complete projections at 256 tokens; Stage 18 raises the batch to 512 tokens.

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
- 2026-12-13: Stage 6 Q4_K and Q6_K independent decoder parity passed exactly.
- 2026-12-13: Stage 7 bounded CUDA linear smoke passed on GTX 1650 (Q4_K max error 2.3842e-7; Q6_K 1.5497e-6; peak allocated VRAM 8.27 MiB).
- 2026-12-13: Stage 8 Triton SM75 compile/launch probe passed on GTX 1650; 4096 elements, max absolute error 0.0.
- 2026-12-13: Stage 9 Triton Q4_K decoder parity passed exactly on 32 real blocks; 8,192 values, max error 0, RMSE 0, peak allocated VRAM 0.13 MiB.
- 2026-12-13: Stage 10 Triton Q6_K decoder parity passed exactly on 32 real blocks; 8,192 values, max error 0, RMSE 0, peak allocated VRAM 0.13 MiB.
- 2026-12-13: Stage 11 fused Q4_K decode+GEMM passed on GTX 1650 (SM75): max abs error 3.5763e-7, RMSE 1.2725e-7, 0.13 MiB peak allocated VRAM; first-call kernel time 0.344327 s.
- 2026-12-13: Stage 12 fused Q6_K decode+GEMM passed on GTX 1650 (SM75): max abs error 5.7220e-6, RMSE 1.8804e-6, peak allocated VRAM 0.20 MiB; first-call kernel time 0.311581 s.
- 2026-12-13: Stage 13 Q4_K/Q6_K fused GEMM passed at 128 output rows. Q4_K 95 µs / 0.45 MiB; Q6_K 130 µs / 0.83 MiB; both within numerical tolerance.
- 2026-12-13: Stage 14 64-token fused GEMM scaling passed: Q4_K 0.938 ms / 1.71 MiB; Q6_K 1.106 ms / 2.50 MiB.
- 2026-12-13: Stage 15 passed: Q4_K all 256 rows at 64 tokens (1.791 ms / 2.11 MiB); Q6_K 512 rows (4.313 ms / 4.75 MiB).
- 2026-12-13: Stage 16 complete Q6_K projection passed at 64 tokens: 5,376 output rows, 44.447 ms warmed median, 35.61 MiB peak allocation, max error 1.34e-5.
- 2026-12-13: Stage 17 both complete selected projections passed at 256 tokens: Q4_K 8.228 ms / 6.24 MiB; Q6_K 131.567 ms / 42.40 MiB; max errors 2.62e-6 and 1.53e-5.
- 2026-12-13: Stage 18 both complete selected projections passed at 512 tokens: Q4_K 16.520 ms / 11.74 MiB; Q6_K 262.931 ms / 54.65 MiB; max errors 3.81e-6 and 2.10e-5.
- 2026-12-13: Stage 19 both complete selected projections passed at 1,024 tokens: Q4_K 32.927 ms / 23.74 MiB; Q6_K 530.874 ms / 80.15 MiB; max errors 3.81e-6 and 2.29e-5.
- 2026-12-13: Stage 20 complete Q6_K QKV projection `[5376, 21504]` passed at 16 tokens: 33.284 ms, 92.33 MiB peak, max error 3.05e-5.
- 2026-12-13: Stage 21 complete Q6_K MLP fc1 `[5376, 28672]` passed at 4 tokens: 11.183 ms, 121.11 MiB peak, max error 6.10e-5.
- 2026-12-13: Stage 22 complete Q6_K MLP fc2 `[14336, 5376]` passed at 4 tokens: 5.636 ms, 60.59 MiB peak, max error 1.91e-5.
- 2026-12-13: Stage 23 complete Q6_K MLP fc1 `[5376, 28672]` passed at 16 tokens: 44.324 ms, 122.66 MiB peak, max error 5.34e-5.
- 2026-12-13: Stage 24 complete Q6_K MLP fc2 `[14336, 5376]` passed at 16 tokens: 22.286 ms, 61.50 MiB peak, max error 2.29e-5.


## Licensing requirement
The reference HyperFlow H3 Flash code is licensed under Apache License 2.0. Apply that code license to this repository when the implementation is release-ready, as requested; do not add it prematurely. Preserve relevant upstream attribution and applicable notices from the reference `THIRD_PARTY_NOTICES.md` for any adapted code. Important distinction: the reference's MiniMax-H3 model weights/GGUF quantizations are separately licensed under the MiniMax H3 Community License Agreement, not Apache-2.0. Audit code, dependencies, assets, and model licenses before release.


### Stage 14 — 64-token fused GEMM scaling: PASS

Both formats passed on GTX 1650 (SM75), with 128 output rows and five warmed launches. Q4_K (`64 × 128 × 5,376`): max error 2.03e-6, RMSE 3.40e-7, 0.938 ms median, 1.71 MiB peak allocated VRAM. Q6_K (`64 × 128 × 7,168`): max error 1.05e-5, RMSE 2.06e-6, 1.106 ms median, 2.50 MiB peak. Both remain well within the 2e-4 tolerance. These timings are bounded kernel measurements, not end-to-end throughput.

### Stage 15 — larger output-row coverage: PASS

At 64 tokens, Q4_K passed all 256 output rows (max error 2.38e-6, RMSE 4.97e-7, 1.791 ms, 2.11 MiB). Q6_K passed 512 output rows (max error 1.34e-5, RMSE 2.23e-6, 4.313 ms, 4.75 MiB). Both within 2e-4 tolerance.

### Stage 16 — complete Q6_K output projection: PASS

All 5,376 output rows × 7,168 input features at 64 tokens passed. Max error 1.34e-5, RMSE 2.00e-6, median warmed kernel 44.447 ms, peak allocated VRAM 35.61 MiB.

### Stage 17 — full projection token scaling: PASS

At 256 tokens, Q4_K passed all 256 rows (max error 2.62e-6, RMSE 4.91e-7, 8.228 ms, 6.24 MiB). Q6_K passed all 5,376 rows (max error 1.53e-5, RMSE 2.00e-6, 131.567 ms, 42.40 MiB). Both within 2e-4 tolerance.

### Stage 18 — 512-token full projection scaling: PASS

At 512 tokens, Q4_K passed all 256 rows (max error 3.81e-6, RMSE 5.08e-7, 16.520 ms, 11.74 MiB). Q6_K passed all 5,376 rows (max error 2.10e-5, RMSE 2.11e-6, 262.931 ms, 54.65 MiB). Both within 2e-4 tolerance. Doubling the batch from 256 to 512 tokens approximately doubled execution time for both formats.

### Stage 19 — 1,024-token full projection scaling: PASS

At 1,024 tokens, Q4_K passed all 256 rows (max error 3.81e-6, RMSE 5.07e-7, 32.927 ms, 23.74 MiB). Q6_K passed all 5,376 rows (max error 2.29e-5, RMSE 2.11e-6, 530.874 ms, 80.15 MiB). Both within 2e-4 tolerance; doubling from 512 tokens approximately doubled execution time.

### Stage 20 — full Q6_K QKV projection: PASS

The complete `blocks.0.attn.qkv_proj.weight` projection `[5,376, 21,504]` passed at 16 tokens. Max error 3.05e-5, RMSE 4.04e-6, median warmed kernel 33.284 ms, peak allocated VRAM 92.33 MiB. This confirms the kernel on a much wider attention projection.

### Stage 21 — full Q6_K MLP fc1 projection: PASS

The complete `blocks.0.mlp.fc1.weight` projection `[5,376, 28,672]` passed at 4 tokens. Max error 6.10e-5, RMSE 8.67e-6, median warmed kernel 11.183 ms, peak allocated VRAM 121.11 MiB. Passed the 2e-4 tolerance.

### Stage 22 — full MLP fc2 projection: PASS

The complete Q6_K `blocks.0.mlp.fc2.weight` projection `[14,336, 5,376]` passed at 4 tokens. Max error 1.91e-5, RMSE 3.08e-6, median warmed kernel 5.636 ms, peak allocated VRAM 60.59 MiB. Passed the 2e-4 tolerance.

### Stage 23 — full MLP fc1 projection at 16 tokens: PASS

The complete Q6_K `blocks.0.mlp.fc1.weight` projection `[5,376, 28,672]` passed at 16 tokens. Max error 5.34e-5, RMSE 7.66e-6, median warmed kernel 44.324 ms, peak allocated VRAM 122.66 MiB. Compared with 4 tokens, runtime scaled approximately 3.96× while peak allocation remained nearly unchanged. Passed the 2e-4 tolerance.

### Stage 24 — full MLP fc2 projection at 16 tokens: PASS

The complete Q6_K `blocks.0.mlp.fc2.weight` projection `[14,336, 5,376]` passed at 16 tokens. Max error 2.29e-5, RMSE 3.07e-6, median warmed kernel 22.286 ms, peak allocated VRAM 61.50 MiB. Runtime scaled approximately 3.95× from 4 to 16 tokens while peak allocation remained nearly unchanged. Passed the 2e-4 tolerance.

### Stage 25 — full MLP fc1 projection at 64 tokens: AWAITING TEST

`debug/25_full_q6k_mlp_fc1_64_tokens.py` validates the complete Q6_K `blocks.0.mlp.fc1.weight` projection `[5,376, 28,672]` at 64 tokens.


- 2026-12-13: Stage 25 complete Q6_K MLP fc1 [5,376, 28,672] passed at 64 tokens: max error 6.10e-5, RMSE 7.65e-6, 131.032 ms median warmed kernel, 129.00 MiB peak allocated VRAM. Compared with 16 tokens, runtime increased 2.96× for 4× tokens; peak allocation increased only 6.34 MiB.
- Stage 26: `debug/26_full_mlp_fc2_64_tokens.py` tests the complete MLP fc2 [14,336, 5,376] at 64 tokens. Awaiting user execution.


- 2026-12-13: Stage 26 complete Q6_K MLP fc2 [14,336, 5,376] passed at 64 tokens: max error 2.29e-5, RMSE 3.06e-6, 66.969 ms median warmed kernel, 65.50 MiB peak allocated VRAM. Compared with 16 tokens, runtime increased 3.00× for 4× tokens; peak allocation increased 4.00 MiB. Both MLP projections pass at 4, 16 and 64 tokens.
- Stage 27: `debug/27_full_q6k_mlp_fc1_256_tokens.py` tests the complete MLP fc1 [5,376, 28,672] at 256 tokens. Awaiting user execution.


- 2026-12-13: Stage 27 complete Q6_K MLP fc1 [5,376, 28,672] passed at 256 tokens: max error 6.10e-5, RMSE 7.64e-6, 528.341 ms median warmed kernel, 153.84 MiB peak allocated VRAM. Compared with 64 tokens, runtime scaled 4.03× for 4× tokens; peak allocation increased 24.84 MiB.
- Stage 28: `debug/28_full_mlp_fc2_256_tokens.py` tests the complete MLP fc2 [14,336, 5,376] at 256 tokens. Awaiting user execution.


- 2026-12-13: Stage 28 complete Q6_K MLP fc2 [14,336, 5,376] passed at 256 tokens: max error 2.29e-5, RMSE 3.06e-6, 262.418 ms median warmed kernel, 80.29 MiB peak allocated VRAM. Compared with 64 tokens, runtime scaled 3.92× for 4× tokens; peak allocation increased 14.79 MiB.
- Stage 29: `debug/29_full_q6k_mlp_fc1_512_tokens.py` tests complete MLP fc1 [5,376, 28,672] at 512 tokens. Awaiting user execution.


- 2026-12-13: Stage 29 complete Q6_K MLP fc1 [5,376, 28,672] passed at 512 tokens: max error 9.92e-5, RMSE 8.70e-6, 1,058.196 ms median warmed kernel, 187.09 MiB peak allocated VRAM. Doubling tokens from 256 produced 2.00× runtime and +33.25 MiB peak allocation.
- Stage 30: `debug/30_full_mlp_fc2_512_tokens.py` tests complete MLP fc2 [14,336, 5,376] at 512 tokens. Awaiting user execution.


- 2026-12-13: Stage 30 complete Q6_K MLP fc2 [14,336, 5,376] passed at 512 tokens: max error 2.29e-5, RMSE 3.07e-6, 527.517 ms median warmed kernel, 98.79 MiB peak allocated VRAM. Doubling tokens from 256 produced 2.01× runtime and +18.50 MiB peak allocation.
- Stage 31: `debug/31_full_q6k_mlp_fc1_1024_tokens.py` tests complete MLP fc1 [5,376, 28,672] at 1,024 tokens. Awaiting user execution.


- 2026-12-13: Stage 31 complete Q6_K MLP fc1 [5,376, 28,672] passed at 1,024 tokens: max error 9.92e-5, RMSE 8.70e-6, 2,121.456 ms median warmed kernel, 254.59 MiB peak allocated VRAM. Doubling tokens from 512 produced 2.01× runtime and +67.50 MiB peak allocation.
- Stage 32: `debug/32_full_mlp_fc2_1024_tokens.py` tests complete MLP fc2 [14,336, 5,376] at 1,024 tokens. Awaiting user execution.


- 2026-12-13: Stage 32 complete Q6_K MLP fc2 [14,336, 5,376] passed at 1,024 tokens: max error 2.67e-5, RMSE 3.07e-6, 1,059.778 ms median warmed kernel, 138.29 MiB peak allocated VRAM. Doubling tokens from 512 produced 2.01× runtime and +39.50 MiB peak allocation.
- Stage 33: `debug/33_full_q6k_mlp_fc1_2048_tokens.py` tests complete MLP fc1 [5,376, 28,672] at 2,048 tokens. Awaiting user execution.


- 2026-12-13: Stage 33 complete Q6_K MLP fc1 [5,376, 28,672] passed at 2,048 tokens: max error 1.07e-4, RMSE 8.70e-6, 4,253.828 ms median warmed kernel, 386.59 MiB peak allocated VRAM. Doubling tokens from 1,024 produced 2.00× runtime and +132.00 MiB peak allocation; error remains below 2e-4 tolerance.
- Stage 34: `debug/34_full_mlp_fc2_2048_tokens.py` tests complete MLP fc2 [14,336, 5,376] at 2,048 tokens. Awaiting user execution.


- 2026-12-13: Stage 34 complete Q6_K MLP fc2 [14,336, 5,376] passed at 2,048 tokens: max error 2.67e-5, RMSE 3.07e-6, 2,131.064 ms median warmed kernel, 214.29 MiB peak allocated VRAM. Doubling tokens from 1,024 produced 2.01× runtime and +76.00 MiB peak allocation.
- Stage 35: `debug/35_full_q6k_mlp_fc1_4096_tokens.py` extends complete MLP fc1 [5,376, 28,672] to 4,096 tokens. Awaiting user execution.


## Stage 35 — full Q6_K MLP fc1 at 4,096 tokens: PASS

- Complete `blocks.0.mlp.fc1.weight` [5,376, 28,672] passed on GTX 1650 (SM75).
- Max absolute error 1.0681152e-4; RMSE 8.6972805e-6; median warmed kernel 8.575375 s; peak allocated VRAM 652.59 MiB.
- Compared with 2,048 tokens, runtime scaled 2.02× and peak allocation increased 266.00 MiB. Passed the 2e-4 tolerance.

## Stage 36 — full Q6_K MLP fc2 at 4,096 tokens: AWAITING TEST

- Pushed `debug/36_full_mlp_fc2_4096_tokens.py`.
- Tests the complete `blocks.0.mlp.fc2.weight` [14,336, 5,376] projection at 4,096 tokens against GGUF reference dequantization + PyTorch F.linear.
- Five warmed repeats; tolerance 2e-4; compact one-line JSON output.


## Stage 36 — full Q6_K MLP fc2 at 4,096 tokens: PASS

- Complete `blocks.0.mlp.fc2.weight` [14,336, 5,376] passed on GTX 1650 (SM75).
- Max absolute error 2.6702881e-5; RMSE 3.0649865e-6; median warmed kernel 4.278631 s; peak allocated VRAM 368.29 MiB.
- Compared with 2,048 tokens, runtime scaled 2.01× and peak allocation increased 154.00 MiB. Passed the 2e-4 tolerance.

## Stage 37 — full Q6_K MLP fc1 at 8,192 tokens: AWAITING TEST

- Pushed `debug/37_full_q6k_mlp_fc1_8192_tokens.py`.
- Extends the complete `blocks.0.mlp.fc1.weight` [5,376, 28,672] projection to 8,192 tokens.
- Five warmed repeats; tolerance 2e-4; compact one-line JSON output.


## Stage 37 — full Q6_K MLP fc1 at 8,192 tokens: PASS

- Complete Q6_K `fc1` [5,376, 28,672] passed at 8,192 tokens on GTX 1650 (SM75).
- Max absolute error 1.0681152e-4; RMSE 8.6972477e-6; median warmed kernel 17.266035 s; peak allocated VRAM 1,184.59 MiB.
- Runtime doubled from 4,096 tokens (17.266 s); peak allocation rose by 532.00 MiB. Within 2e-4 tolerance.

## Stage 38 — full Q6_K MLP fc2 at 8,192 tokens: AWAITING TEST

- Added `debug/38_full_mlp_fc2_8192_tokens.py` to validate the complete `fc2` [14,336, 5,376] projection at 8,192 tokens.
- Five warmed repeats, GGUF dequantization + PyTorch reference, 2e-4 tolerance, compact one-line JSON output.


## Stage 38 — full Q6_K MLP fc2 at 8,192 tokens: PASS

- Complete Q6_K `fc2` [14,336, 5,376] passed at 8,192 tokens on GTX 1650 (SM75).
- Max absolute error 3.0517578e-5; RMSE 3.0643282e-6; median warmed kernel 8.626630 s; peak allocated VRAM 676.29 MiB.
- Runtime scaled 2.02× from 4,096 tokens; peak allocation rose by 308.00 MiB. Within 2e-4 tolerance.

## Stage 39 — full Q6_K MLP fc1 at 16,384 tokens: AWAITING TEST

- Added `debug/39_full_q6k_mlp_fc1_16384_tokens.py` to validate complete `fc1` [5,376, 28,672] at 16,384 tokens.
- Five warmed repeats; GGUF dequantization + PyTorch reference; 2e-4 tolerance; compact one-line JSON output.


## Stage 39 — full Q6_K MLP fc1 at 16,384 tokens: PASS

- Complete Q6_K `fc1` [5,376, 28,672] passed on GTX 1650 (SM75).
- Max absolute error 1.2207031e-4; RMSE 8.6954469e-6; median warmed kernel 34.947441 s; peak allocated VRAM 2,248.59 MiB.
- Compared with 8,192 tokens, runtime scaled 2.02× and peak allocated VRAM increased 1,064.00 MiB. The full projection fits within the 4 GB GPU and remains inside the 2e-4 tolerance.

## Stage 40 — full Q6_K MLP fc2 at 16,384 tokens: AWAITING TEST

- Added `debug/40_full_mlp_fc2_16384_tokens.py` to validate complete `fc2` [14,336, 5,376] at 16,384 tokens.
- Five warmed repeats; GGUF reference dequantization + PyTorch F.linear; 2e-4 tolerance; compact one-line JSON output.


## Stage 40 — full Q6_K MLP fc2 at 16,384 tokens: PASS

- Complete Q6_K `fc2` [14,336, 5,376] passed on GTX 1650 (SM75).
- Max absolute error 3.0517578e-5; RMSE 3.0644717e-6; median warmed kernel 17.412023 s; peak allocated VRAM 1,292.29 MiB.
- Runtime scaled 2.02× from 8,192 tokens; peak allocation increased 616.00 MiB. Together with Stage 39, both complete MLP projections now pass at 16,384 tokens.

## Stage 41 — full Q6_K attention QKV at 16,384 tokens: AWAITING TEST

- Added `debug/41_full_q6k_qkv_16384_tokens.py` to validate complete `blocks.0.attn.qkv_proj.weight` [5,376, 21,504] at 16,384 tokens.
- Five warmed repeats; GGUF reference dequantization + PyTorch F.linear; 2e-4 tolerance; compact one-line JSON output.


## Stage 41 — full Q6_K attention QKV at 16,384 tokens: PASS

- Complete `blocks.0.attn.qkv_proj.weight` [5,376, 21,504] passed on GTX 1650 (SM75).
- Max absolute error `8.39233398e-5`; RMSE `4.48572746e-6`; median warmed kernel `26.144504 s`; peak allocated VRAM `1,770.44 MiB`.
- The result is within the `2e-4` tolerance. Stages 39–41 now validate both full MLP projections and QKV at 16,384 tokens.

## Stage 42 — full Q4_K factorised K-projection down matrix at 16,384 tokens: AWAITING TEST

- Added `debug/42_full_q4k_k_down_16384_tokens.py` for `blocks.10.attn.k_proj.down.weight` [256, 5,376] at 16,384 tokens.
- Five warmed repeats, GGUF reference dequantization + PyTorch `F.linear`, `2e-4` tolerance, compact JSON output.


## Stage 42 — full Q4_K factorised K-projection down matrix at 16,384 tokens: PASS

- `blocks.10.attn.k_proj.down.weight` [256, 5,376] passed on GTX 1650 (SM75): max abs error `4.2915344e-6`, RMSE `5.0635435e-7`, median warmed kernel `0.524163 s`, peak allocated VRAM `352.74 MiB`.
- Within the `2e-4` tolerance. Q4_K factorised K down projection validated at 16,384 tokens.

## Stage 43 — full Q4_K factorised Q-projection down matrix at 16,384 tokens: PASS

- `blocks.10.attn.q_proj.down.weight` passed at `[256, 10,752]` on GTX 1650 (SM75): max absolute error `9.5367432e-6`, RMSE `5.7303089e-7`, median warmed kernel `1.033909 s`, peak allocated VRAM `689.48 MiB`.
- The initial attempt exposed an incorrect assumed width. GGUF packed payload size established 10,752 input features (`256 × 42 × 144` bytes); the corrected script now validates payload size before reshape. The corrected full Q4_K Triton GEMM passed the `2e-4` tolerance.

## Stage 44 — inspect factorised attention tensor layouts: AWAITING TEST

- Added `debug/44_inspect_factorised_attention_layouts.py` to report the GGUF shapes, quant types, and packed byte counts for block 10 Q/K/V down and up projection tensors.
- This is a metadata-only inspection (no CUDA allocation or kernel launch). Its output will determine the next valid projection test rather than assuming Q/K/V share dimensions.


### Stage 43 — factorised Q-projection down GEMM: PASS

- Corrected logical shape `[512,5376]` passed at 16,384 tokens: max abs error `4.7683716e-6`, RMSE `3.7173902e-7`, median `1.049073 s`, peak VRAM `369.48 MiB`. The original `[256,10752]` result is invalidated.

### Stage 44 — factorised Q/K/V tensor layout inspection: PASS

- Confirmed Q/V down rank 512 and K down rank 256. GGUF dimensions: Q down `[5376,512]`, Q up `[512,7168]`; K down `[5376,256]`, K up `[256,7168]`; V down `[5376,512]`, V up `[512,7168]`. All six tensors exist and are quant type 12 (Q4_K).

### Stage 45 — factorised V-projection down GEMM: AWAITING TEST

- Added `debug/45_full_q4k_v_down_16384_tokens.py` to test V-down logical shape `[512,5376]` at 16,384 tokens. Five warmed repeats; GGUF reference parity; `2e-4` tolerance.

### Stage 45 — factorised V-projection down GEMM: PASS

- V-down logical shape `[512,5376]` passed at 16,384 tokens: max abs error `7.6293945e-6`, RMSE `6.8402011e-7`, median `1.048097 s`, peak VRAM `369.48 MiB`. Q/K/V down projections are now all validated at their actual rank dimensions.

### Stage 46 — factorised Q-projection up GEMM: AWAITING TEST

- Next test `blocks.10.attn.q_proj.up.weight`, logical shape `[7168,512]`, at 16,384 tokens against GGUF reference dequantization and PyTorch `F.linear`.


### Stage 46 — factorised Q-projection up GEMM: PASS

- Q-up logical shape `[7168,512]` passed at 16,384 tokens: max abs error `1.2207031e-4`, RMSE `1.5639151e-6`, median `1.607578 s`, peak VRAM `481.97 MiB`.

### Stage 47 — factorised K-projection up GEMM: AWAITING TEST

- Next test `blocks.10.attn.k_proj.up.weight`, logical shape `[7168,256]`, at 16,384 tokens against GGUF reference dequantization and PyTorch `F.linear`.


### Stage 47 — factorised K-projection up GEMM: PASS

- K-up logical shape `[7168,256]` passed at 16,384 tokens: max abs error `1.4495850e-4`, RMSE `1.8969407e-6`, median `0.844744 s`, peak VRAM `464.98 MiB`.

### Stage 48 — factorised V-projection up GEMM: AWAITING TEST

- Next test `blocks.10.attn.v_proj.up.weight`, logical shape `[7168,512]`, at 16,384 tokens against GGUF reference dequantization and PyTorch `F.linear`.


### Stage 48 — factorised V-projection up GEMM: PASS

- Corrected V-up logical shape `[7168,512]` passed at 16,384 tokens: max abs error `4.1961670e-5`, RMSE `1.1617161e-6`, median `1.607626 s`, peak VRAM `481.97 MiB`. Initial script attempt was invalid due to an incorrect rank setting; corrected script validates the 2,064,384-byte payload.

### Factorised Q/K/V matrix validation milestone: COMPLETE

- All six Q/K/V down/up factor matrices have independently passed full-shape 16,384-token Triton parity tests at their actual ranks: Q 512/512, K 256/256, V 512/512. Next milestone is sequential down+up composition validation.


### Stage 49 — sequential factorised Q down+up composition: AWAITING TEST

- Test the complete Q path at 16,384 tokens: input `[16384,5376]` → down/rank `[16384,512]` → up/output `[16384,7168]`.
- Both quantized Triton GEMMs run sequentially; final output is compared against sequential PyTorch `F.linear` with GGUF-dequantized weights. Five warmed end-to-end repeats; `2e-4` maximum-error tolerance.


### Stage 49 — sequential factorised Q down+up composition: PASS

- Q path `[16384,5376] → [16384,512] → [16384,7168]` passed: max abs error `2.4795532e-5`, RMSE `1.2890121e-6`, median combined kernel time `2.653491 s`, peak VRAM `1603.45 MiB`.
- The intermediate remains on GPU; final output matches sequential PyTorch reference within `2e-4`.

### Stage 50 — sequential factorised K down+up composition: AWAITING TEST

- Test K path `[16384,5376] → [16384,256] → [16384,7168]`, retaining the rank-256 intermediate on GPU and comparing against sequential PyTorch reference.


### Stage 50 — sequential factorised K down+up composition: PASS

- K path `[16384,5376] → [16384,256] → [16384,7168]` passed: max abs error `2.4795532e-5`, RMSE `1.4046205e-6`, median combined kernel time `1.369237 s`, peak VRAM `1585.72 MiB`.
- The rank-256 intermediate remains on GPU; final output matches sequential PyTorch reference within `2e-4`.

### Stage 51 — sequential factorised V down+up composition: AWAITING TEST

- Test V path `[16384,5376] → [16384,512] → [16384,7168]`, retaining the rank-512 intermediate on GPU and comparing against sequential PyTorch reference.


### Stage 51 — sequential factorised V down+up composition: PASS

- V path `[16384,5376] → [16384,512] → [16384,7168]` passed: max abs error `2.9563904e-5`, RMSE `1.7555146e-6`, median combined time `2.653519 s`, peak VRAM `1603.45 MiB`.
- Q, K and V factorised compositions are now individually validated end-to-end.

### Stage 52 — complete factorised Q/K/V composition: AWAITING TEST

- Added `debug/52_q4k_factorised_qkv_composition_16384_tokens.py` to execute all three down+up paths from a shared input, reusing intermediate scratch and retaining Q/K/V outputs. Each output is checked against its sequential PyTorch reference. Five warmed repeats; `2e-4` tolerance.


### Stage 52 — complete factorised Q/K/V composition: PASS

- All three projections passed in one run at 16,384 tokens. Q max error `2.4795532e-5`, K `2.4795532e-5`, V `2.9563904e-5`; all within `2e-4`.
- Combined median time `6.675618 s`; peak VRAM `2520.61 MiB`. Each path matches its sequential PyTorch reference.

### Stage 53 — packed factorised QKV output: AWAITING TEST

- Added `debug/53_q4k_factorised_packed_qkv_16384_tokens.py` to write Q, K and V directly into one contiguous `[16384,21504]` output tensor, checking each slice against the independent PyTorch reference.


### Stage 53 — packed factorised QKV output: PASS

- Q/K/V sequential down+up results were written directly into a contiguous `[16384,21504]` tensor. All three slices matched the PyTorch references within `2e-4`.
- Max errors: Q `2.4795532e-5`, K `2.4795532e-5`, V `2.9563904e-5`. Combined median `6.667489 s`; peak VRAM `2184.61 MiB`.

### Stage 54 — attention geometry metadata inspection: AWAITING TEST

- Added CPU-only `debug/54_inspect_attention_geometry.py` to retrieve actual GGUF attention/head/RoPE metadata and tensor shapes before designing the attention kernel. Head geometry will not be guessed from projection widths.


### Stage 54 — attention tensor geometry: PASS

- 299 attention/RoPE-related tensors inventoried. Q/K/V output width is 7168; q_norm/k_norm vectors are 128 elements, suggesting (not yet proving) 56 heads × 128 dimensions.
- `rope.inv_freq` contains 16 values. Exact rotary semantics still need verification; metadata filter yielded no matching metadata keys.

### Stage 55 — RoPE and metadata audit: AWAITING TEST

- Added CPU-only `debug/55_inspect_rope_metadata_and_values.py` to report all GGUF metadata keys, exact RoPE inverse frequencies, and attention block-type counts before attention implementation.


### Stage 55 — RoPE geometry confirmed: PASS

- GGUF metadata is limited to three generic GGUF keys; exact `rope.inv_freq` values match `theta=10000`, `rope_freq_dim=16`.
- Upstream HyperFlow-H3 and Diffusers MiniMax-H3 source confirm 56 heads x 128 dimensions, full packed-sequence self-attention, Q/K per-head RMSNorm, 3-axis t/h/w RoPE, split-half rotation on the leading 96 dimensions, and 32 untouched dimensions. RoPE applies to Q and K only.

### Stage 56 — Triton partial 3-axis RoPE kernel parity: AWAITING TEST

- Added CUDA test `debug/56_triton_minimax_h3_partial_rope_4096_tokens.py` comparing Triton with a PyTorch reference at 4096 tokens.


### Stage 56 — partial 3-axis RoPE: PASS

- GTX 1650 / SM75, 4096 tokens: max error `4.77e-7`, RMSE `2.98e-8`, exact preservation of 32 non-rotary channels; median `1.692 ms`.

### Stage 57 — fused Q/K RMSNorm + partial RoPE: AWAITING TEST

- Added `debug/57_triton_qk_rmsnorm_partial_rope_4096_tokens.py` for Q/K per-head RMSNorm followed by 3-axis partial RoPE, checked independently against PyTorch.


### Stage 57 — fused Q/K RMSNorm + partial RoPE: PASS

- GTX 1650 / SM75, 4096 tokens, 56 heads x 128 dimensions. Q max error 1.90735e-6 (RMSE 5.00998e-8); K max error 1.90735e-6 (RMSE 4.84136e-8).
- Paired Q+K kernel median 5.571 ms. Both outputs match the PyTorch reference; attention itself remains the next validation target.

### Stage 58 — full non-causal self-attention parity: AWAITING TEST

- Added debug/58_triton_full_self_attention_256_tokens.py. Tests the confirmed full, non-causal sequence attention at 256 tokens with 56 heads x 128 dimensions against PyTorch SDPA.
- This is an initial bounded parity test; it is not yet the final tiled/online-softmax implementation needed for long sequences.


### Stage 58 — compile correction

- Fixed the Triton attention scale expression: cast the constexpr head dimension into a float32 scalar before `tl.sqrt`. This resolves the reported integer-operand compilation error. Hardware rerun is pending; no parity result is claimed.


### Stage 58 — full non-causal self-attention: PASS

- 256-token GTX 1650 / SM75 parity against PyTorch SDPA passed: max error `1.13249e-6`, RMSE `5.20605e-8`, median `16.802 ms`.
- Correctness established for the bounded direct kernel. Online-softmax tiling remains necessary for scalable sequence lengths.


### Stage 59 — tiled online-softmax attention: PASS

- GTX 1650 / SM75, 256 tokens, K/V tile 64: max error `9.23872e-7`, RMSE `5.13686e-8`, median `20.095 ms`. Matches PyTorch SDPA. Next test the same kernel at 1,024 tokens.


### Stage 60 — tiled online-softmax attention at 1,024 tokens: PASS

- GTX 1650 / SM75, 1,024 tokens, K/V tile 64: max error `7.15256e-7`, RMSE `3.76466e-8`, median `219.402 ms`. Matches PyTorch SDPA. Next test at 4,096 tokens.


### Stage 61 — tiled online-softmax attention at 4,096 tokens: PASS

- GTX 1650 / SM75, 4,096 tokens, K/V tile 64: max error `5.96046e-7`, RMSE `3.22498e-8`, median `3.846 s`. Matches PyTorch SDPA. Next test at 8,192 tokens.


### Stage 62 — tiled online-softmax attention at 8,192 tokens: PASS

- GTX 1650 / SM75, 8,192 tokens, K/V tile 64: max error `5.51343e-7`, RMSE `3.13881e-8`, median `18.322 s`. Matches PyTorch SDPA. Next test at 16,384 tokens.


### Stage 63 — 16,384-token online-softmax attention: PASS; optimization required

- GTX 1650 / SM75, 16,384 tokens: max error `5.21541e-7`, RMSE `3.08422e-8`, median `80.019 s`. Correct against PyTorch SDPA, but one query row per program rereads K/V for every query. Stop scaling this version; next implement query-tiled FlashAttention-style K/V reuse and benchmark it at moderate length.


### Stage 64 — query-tiled attention configuration rejected

- Initial tile/warp configuration exceeded GTX 1650 shared-memory capacity (73,728 requested vs 65,536 available). No correctness result. Stage 65 uses smaller tiles, fewer warps, one stage, and a 256-token smoke test.


### Stage 65 — query-tiled attention compile failure

- Triton compilation failed at the dot operation even after reducing tile/warp resources. Exact lowering cause is not established from the truncated diagnostic. Stage 66 uses explicit FP32 reductions with 4x16 tiles at 256 tokens.


## Stage 66 — query-tiled online-softmax reduction attention: PASS

- GTX 1650 / SM75, 256 tokens, query tile 4, key tile 16. Max abs error `9.53674e-7`, RMSE `5.23322e-8`, median kernel `17.723 ms`. Explicit FP32 reductions compile and match PyTorch SDPA. This is the current safe query-tiled baseline after the Stage 64 shared-memory and Stage 65 dot-compilation failures.

## Stage 67 — query-tiled reduction attention at 512 tokens: AWAITING TEST

- Added `debug/67_triton_query_tiled_reduction_attention_512_tokens.py`, preserving the Stage 66 kernel and tile configuration while increasing only sequence length to 512. Three timed repeats; compact JSON output.


## Stage 67 — query-tiled reduction attention at 512 tokens: PASS

- GTX 1650 / SM75, 512 tokens, query tile 4, key tile 16: max abs error `7.74860e-7`, RMSE `4.39499e-8`, median kernel `70.988 ms`. Matches PyTorch SDPA with the explicit FP32 reduction kernel.

## Stage 68 — query-tiled reduction attention at 1,024 tokens: AWAITING TEST

- Added `debug/68_triton_query_tiled_reduction_attention_1024_tokens.py`, retaining the validated Stage 67 kernel and tile sizes; only sequence length changes. Three timed repeats.


## Stage 68 — query-tiled reduction attention at 1,024 tokens: PASS

- GTX 1650 / SM75, 1,024 tokens, query tile 4, key tile 16: max abs error `7.59959e-7`, RMSE `3.85960e-8`, median kernel `202.072 ms`. Matches PyTorch SDPA.

## Stage 69 — query-tiled reduction attention at 2,048 tokens: AWAITING TEST

- Added `debug/69_triton_query_tiled_reduction_attention_2048_tokens.py`, preserving the validated Stage 68 kernel and tile configuration; only sequence length changes to 2,048. Three timed repeats.


## Stage 69 — query-tiled reduction attention at 2,048 tokens: PASS

- GTX 1650 / SM75, 2,048 tokens, query tile 4, key tile 16: max abs error `6.55651e-7`, RMSE `3.53393e-8`, median kernel `813.902 ms`. Excellent agreement with PyTorch SDPA; doubling tokens produced approximately 4.03x runtime, as expected for quadratic attention.

## Stage 70 — query-tiled reduction attention at 4,096 tokens: AWAITING TEST

- Added `debug/70_triton_query_tiled_reduction_attention_4096_tokens.py`. Retains the validated kernel and 4x16 tiles; only sequence length changes to 4,096.


## Stage 70 — query-tiled reduction attention at 4,096 tokens: PASS

- GTX 1650 / SM75, 4,096 tokens, query tile 4, key tile 16: max abs error `5.81145e-7`, RMSE `3.34457e-8`, median kernel `3.27920 s`. Excellent agreement with PyTorch SDPA; doubling tokens produced approximately 4.03x runtime.

## Stage 71 — query-tiled reduction attention at 8,192 tokens: AWAITING TEST

- Added `debug/71_triton_query_tiled_reduction_attention_8192_tokens.py`. Retains the validated kernel and 4x16 tiles; only sequence length changes to 8,192.


## Stage 71 — query-tiled reduction attention at 8,192 tokens: PASS

- GTX 1650 / SM75, 8,192 tokens, query tile 4, key tile 16: max abs error `7.74860e-7`, RMSE `3.23503e-8`, median kernel `13.3182 s`. Excellent agreement with PyTorch SDPA; doubling tokens produced approximately 4.06x runtime.

## Stage 72 — query-tiled reduction attention at 16,384 tokens: AWAITING TEST

- Added `debug/72_triton_query_tiled_reduction_attention_16384_tokens.py`. Retains the validated kernel and 4x16 tiles; only sequence length changes to 16,384. Runtime is expected to be around 53 seconds from observed scaling.


## Stage 72 — query-tiled reduction attention at 16,384 tokens: PASS

- GTX 1650 / SM75, 16,384 tokens, query tile 4 and key tile 16: max abs error `6.03497e-7`, RMSE `3.19320e-8`, median kernel `54.3786 s`. Excellent agreement with PyTorch SDPA; doubling tokens produced approximately 4.09x runtime.

## Stage 73 — query tile 8 performance comparison at 16,384 tokens: AWAITING TEST

- Added `debug/73_triton_query_tiled_reduction_attention_16384_tokens_bq8.py`. Same workload and kernel, changing only query tile from 4 to 8 to measure K/V reuse and runtime on SM75.


### Stage 73 — query tile 8 performance comparison at 16,384 tokens: PASS

- GTX 1650 / SM75, 16,384 tokens, 56 heads x 128 dimensions, query tile 8 / key tile 16: max abs error `6.03497e-7`, RMSE `3.19320e-8`, median `56.9149 s`.
- Numerically matches PyTorch SDPA. It is approximately 4.66% slower than Stage 72's query tile 4 result (`54.3786 s`); no speedup. Keep query tile 4 / key tile 16 as the validated attention baseline. No further isolated attention tile benchmarks are planned.

### Next milestone — retained transformer block reconstruction

- Return to the staged plan's Stage 4: map one actual retained block using the checkpoint's tensor names/shapes, source implementation and original logical indices; then validate its complete forward path from projections through normalization/RoPE, attention, MLP, modulation and residuals. Do not claim a full block until the integrated result is tested.


### Stage 74 — representative retained block tensor map: AWAITING TEST

- Added `debug/74_inspect_retained_block10_tensor_map.py`. It inventories block 10's actual GGUF tensors, reports logical shapes/types/packed sizes, and checks down/up factor rank compatibility. Read-only; compact JSON; no CUDA or disk writes.
- Block 10 is selected because its factorised Q/K/V projections have real-checkpoint parity results. This is the first concrete block-reconstruction step; no full-block correctness is claimed yet.


### Stage 75 — block 10 AdaLN projection: AWAITING TEST

- Added `debug/75_block10_adaln_projection.py` to load the actual block-10 BF16 AdaLN projection and validate FP32 SiLU, BF16 linear projection, six modulation groups, three-modality row order and timestep/modality indexing against the HyperFlow reference.
- Synthetic two-pair input only; no CUDA/model-wide load/disk writes. Awaiting local result.


- Stage 75 harness correction: the first run showed GGUFReader exposes BF16 payloads as `uint8` bytes. The loader now checks byte length and reinterprets little-endian uint16 words as BF16. The original run did not validate model math; rerun the corrected script.


### Stage 75 — PASS

- Actual block-10 BF16 AdaLN projection passed. The six modulation groups and timestep/modality row selection both matched the source layout exactly (`max_abs_error=0.0`).

### Stage 76 — AWAITING TEST

- Added `debug/76_block10_swiglu_mlp_composition.py` to run the actual block-10 factorised Q4_K FC1 → SwiGLU → Q6_K FC2 path on 256 CUDA tokens, checking intermediate dimensions and finite output.


### Stage 76 — PASS

- Real block-10 factorised Q4_K FC1 and Q6_K FC2 composed through SwiGLU successfully at 256 tokens. Output `[256,5376]` finite; peak VRAM 176.06 MiB; runtime 0.0952 s.

### Stage 77 — AWAITING TEST

- Added `debug/77_block10_integrated_forward.py` for the integrated actual-weight block-10 forward: AdaLN, factorised QKV, QK RMSNorm, 3-axis partial RoPE, noncausal attention, output projection, SwiGLU and gated residuals at 128 tokens.


### Stage 77 — integrated block-10 forward: awaiting rerun

Initial execution failed before model math because AdaLN output `[1,96768]` was incorrectly reshaped as `[1,6,5376]`. The real layout is `[timestep,3 modalities,6 modulation groups,5376 hidden]`; Stage 75 validated this ordering and row IDs (`timestep_index * 3 + modality_tag`). Corrected `debug/77_block10_integrated_forward.py` now applies that layout. No integrated-forward pass is claimed until rerun succeeds.

- 2026-12-13: Stage 77 initial attempt failed on the incorrect AdaLN reshape; correction pushed for rerun.

Stage 77 second attempt failed at AdaLN because activation was BF16 while checkpoint weight/bias had been promoted to FP32 by the generic loader. Corrected the AdaLN linear to BF16 operands, matching Stage 75's validated BF16 projection. Awaiting rerun; integrated forward remains unvalidated.


### Stage 77 — integrated block-10 forward: PASS

GTX 1650, 128 tokens: all integrated block operations passed with finite `[128,5376]` output. Runtime 0.0932 s; peak allocated VRAM 256.72 MiB. AdaLN used BF16 activation/weight/bias and completed on this SM75 device; this demonstrates execution compatibility, not native BF16 tensor-core acceleration.

### Stage 78 — integrated block-10 forward at 256 tokens: AWAITING TEST

`debug/78_block10_integrated_forward_256.py` repeats the complete real-weight block-10 path at 256 tokens to validate scaling and peak memory.

- 2026-12-13: Stage 77 passed at 128 tokens; Stage 78 pushed for 256-token scaling.


### Stage 78 — integrated block-10 forward at 256 tokens: PASS

GTX 1650: full block-10 forward passed at 256 tokens with finite `[256,5376]` output; 0.1094 s and 306.42 MiB peak allocated VRAM.

### Stage 79 — integrated block-10 forward at 512 tokens: AWAITING TEST

Run `debug/79_block10_integrated_forward_512.py` to check attention scaling and memory at 512 tokens.

- 2026-12-13: Stage 78 passed; Stage 79 pushed.


### Stage 79 — integrated block-10 forward at 512 tokens: PASS

GTX 1650: complete block-10 forward passed at 512 tokens; finite `[512,5376]` output, 0.1189 s, 406.45 MiB peak allocated VRAM.

### Stage 80 — integrated block-10 forward at 1024 tokens: AWAITING TEST

Run `debug/80_block10_integrated_forward_1024.py` to validate the integrated block at 1024 tokens.

- 2026-12-13: Stage 79 passed; Stage 80 pushed.


### Stage 80 — integrated block-10 forward at 1024 tokens: PASS

GTX 1650: full block-10 forward passed at 1024 tokens with finite `[1024,5376]` output; 0.1848 s; peak allocated VRAM 608.53 MiB.

### Stage 81 — integrated block-10 forward at 2048 tokens: AWAITING TEST

Run `debug/81_block10_integrated_forward_2048.py` to check the next sequence-length step and VRAM use.

- 2026-12-13: Stage 80 passed; Stage 81 pushed.


### Stage 81 — integrated block-10 forward at 2048 tokens: PASS

GTX 1650: full block-10 forward passed at 2048 tokens with finite `[2048,5376]` output; 0.3349 s; peak allocated VRAM 1006.67 MiB.

### Stage 82 — integrated block-10 forward at 4096 tokens: AWAITING TEST

Run `debug/82_block10_integrated_forward_4096.py` for the final planned sequence-capacity check. Afterward, shift to validation of other real transformer blocks.

- 2026-12-13: Stage 81 passed; Stage 82 pushed.


### Stage 82 — integrated block-10 forward at 4096 tokens: PASS

GTX 1650: full block-10 forward passed at 4096 tokens; finite `[4096,5376]` output, 0.6965 s, peak allocated VRAM 1806.97 MiB. This is the final planned sequence-length test.

### Stage 83 — all-block factor map: AWAITING TEST

Run `debug/83_all_block_factor_map.py`. It reports compact grouped factor ranks and quant types for all transformer blocks, enabling correct generic block loading.

- 2026-12-13: Stage 82 passed; sequence ladder closed; Stage 83 pushed.


### Stage 83 — all-block factor map: PASS

The GGUF has 47 block namespaces. Factor ranks and quant types differ by block; block 10 cannot be used as a universal rank template. Block 1 uses Q6_K factors, block 2 has larger Q4_K ranks, and later blocks vary. Block 46 reports only `mlp.fc2` in the factor map. Twenty-nine namespaces have no detected factor pairs, but this diagnostic did not inventory every possible tensor name, so these must not be classified as dropped/identity blocks yet.

### Stage 84 — raw tensor inventory: AWAITING TEST

Run `debug/84_raw_block_tensor_inventory.py` to inspect complete tensor names, shapes and quant types for representative blocks, plus compact per-block tensor counts for all 47 namespaces. This determines the actual block families and prevents a false dropped-block assumption.

- 2026-12-13: Stage 83 passed; Stage 84 pushed.


### Stage 84 — raw tensor inventory: PASS

All 47 block namespaces contain tensors. Empty factor signatures from Stage 83 are fused-weight blocks, not dropped blocks. The checkpoint contains fused dense layouts, factorized layouts with variable ranks, and hybrid block 46 (fused QKV/output/FC1 plus factorized FC2). Dispatch must use actual tensor presence, not block index or assumed rank.

### Stage 85 — fused block-0 integrated forward: AWAITING TEST

Run `debug/85_block0_fused_integrated_forward.py`. It exercises block 0's Q6_K fused QKV and dense attention/MLP projections through a complete integrated block forward.

- 2026-12-13: Stage 84 passed; Stage 85 pushed.


### Stage 85 — fused block-0 integrated forward: PASS

GTX 1650, 128 tokens: block 0's real Q6_K fused QKV, dense attention output and dense FC1/FC2 completed the full integrated path. Output `[128,5376]` finite; runtime 4.4021 s; peak allocated VRAM 643.87 MiB.

### Stage 86 — hybrid block-46 integrated forward: AWAITING TEST

Run `debug/86_block46_hybrid_integrated_forward.py`. It validates the hybrid layout: fused QKV/output/FC1 plus factorized Q6_K FC2 at rank 3072.

- 2026-12-13: Stage 85 passed; Stage 86 pushed.


Stage 86 first attempt: expected-byte validation caught a diagnostic shape mistake for factorized FC2-down. Corrected the FC2-down input dimension from 5376 to the actual MLP inner width 14336 (rank 3072); FC2-up remains `[5376,3072]`. Awaiting rerun; no model pass claimed.


### Stage 86 — hybrid block-46 integrated forward: PASS

GTX 1650, 128 tokens: hybrid block 46 passed with fused Q6_K QKV/output/FC1 and factorized Q6_K FC2 (rank 3072). Output `[128,5376]` finite; runtime 3.1952 s; peak allocated VRAM 643.87 MiB. The prior failure was a diagnostic input-dimension mistake, corrected before this successful run.

### Stage 87 — all-factorized block-1 integrated forward: AWAITING TEST

Run `debug/87_block1_integrated_forward.py`. This block uses Q6_K factors with distinct ranks across Q/K/V, attention output, FC1 and FC2; it validates per-projection rank handling.

- 2026-12-13: Stage 86 passed; Stage 87 pushed.


### Stage 87 — all-factorized block-1 integrated forward: PASS

GTX 1650, 128 tokens: all six block-1 projections passed as Q6_K factor pairs with independent ranks (Q/K 768, V 1024, output 1792, FC1 1792, FC2 2560). Output `[128,5376]` finite; runtime 0.1095 s; peak VRAM 703.97 MiB.

### Stage 88 — block-2 mixed integrated forward: AWAITING TEST

Run `debug/88_block2_mixed_integrated_forward.py`. It validates Q4_K factorized attention/FC1 projections with their actual ranks followed by dense Q6_K FC2.

- 2026-12-13: Stage 87 passed; Stage 88 pushed.


### Stage 88 — block-2 mixed integrated forward: PASS

GTX 1650, 128 tokens: factorized Q4_K attention Q/K/V/output and FC1 with actual ranks; dense Q6_K FC2. Finite `[128,5376]` output; runtime 0.7711 s; peak VRAM 1164.47 MiB.

### Stage 89 — block-3 fused mixed-quant integrated forward: AWAITING TEST

Run `debug/89_block3_fused_mixed_integrated_forward.py`. Tests fused Q4_K QKV/output/FC1 with dense Q6_K FC2.

- 2026-12-13: Stage 88 passed; Stage 89 pushed.


### Stage 89 — block-3 fused mixed-quant integrated forward: PASS

GTX 1650, 128 tokens: fused Q4_K QKV/output/FC1 and dense Q6_K FC2 passed. Finite `[128,5376]` output; runtime 3.1175 s; peak VRAM 643.87 MiB.

### Stage 90 — complete block dispatch manifest: AWAITING TEST

Run `debug/90_all_block_dispatch_manifest.py`. It auto-detects projection layout, ranks, and quant types for all 47 blocks and verifies shared tensor presence. Compact output is the blueprint for generic block loading.

- 2026-12-13: Stage 89 passed; Stage 90 pushed.


### Stage 89 — block-3 fused mixed-quant integrated forward: PASS

GTX 1650, 128 tokens: fused Q4_K QKV/output/FC1 and dense Q6_K FC2 passed. Finite `[128,5376]` output; runtime 3.1175 s; peak VRAM 643.87 MiB.

### Stage 90 — dispatch manifest: CORRECTED, AWAITING RERUN

The first result was invalid due to missing per-block prefixes in projection lookup and incorrect factorized Q/K/V detection. No checkpoint failure was established. Corrected `debug/90_all_block_dispatch_manifest.py` now checks full tensor keys and factor down/up pairs. Rerun this script.


### Stage 90 — full block layout census: PASS; rank metadata correction pending rerun

All 47 blocks found; all required shared tensors present. Layout counts: 29 fused/dense/dense/dense, 16 fully factorized, one factorized attention/FC1 with dense FC2, and one fused attention/FC1 with factorized FC2. Quant types recorded in the diagnostic output. The script initially reported factor ranks on the reversed GGUF input axis; it has been corrected to use `shape[-1]`. Rerun Stage 90 to validate exact rank values.


## Stage 90 — checkpoint-wide dispatch census

The supplied rerun confirms 47/47 block namespaces, no missing shared tensors, and four supported layout families (29 fused/dense/dense/dense; 16 fully factorized; one factorized QKV/out/FC1 with dense FC2; one fused QKV/out/FC1 with factorized FC2). Per-block QKV ranks are variable and correctly exposed. A final diagnostic correction changed factorized out/FC1/FC2 rank extraction from the reversed input axis to the rank axis. Rerun Stage 90 once more before freezing the complete dispatch manifest. No model execution result is implied by this inventory.


## Stage 90 — final dispatch manifest PASS

All 47 blocks discovered; all required shared tensors present. Four layout families and all factor ranks are now correctly identified. The checkpoint-wide dispatch inventory is complete.

## Stage 91 — generic loader implementation added; awaiting local smoke

Added `runtime/h3_block_loader.py` for checkpoint-driven fused/factorized/dense projection dispatch and streamed factor execution. Added `debug/91_generic_block_loader_smoke.py` to instantiate all 47 descriptors and run representative projection paths on the GTX 1650. Not yet locally validated.


## Latest status — 2026-12-13

**Stage 90 PASS; Stage 91 pushed / awaiting local execution.**

- Stage 90 confirms all 47 block layouts and all shared tensors. Layout counts: 29 fused/dense/dense/dense; 16 fully factorised; one factorised/factorised/factorised/dense; one fused/dense/dense/factorised.
- Final rank manifest confirms variable factor ranks per projection; the generic loader must use each tensor's actual shape.
- Projection-case integrated check passed for blocks 1, 2, 3 and 46: factorised, mixed, fused and hybrid dispatch all represented; 9.492 s, 596.28 MiB peak VRAM.
- Added `engine/block_dispatch.py` as the first reusable transformer implementation component. It creates immutable block/projection descriptors from checkpoint tensor metadata and validates factor dimensions and required shared tensors.
- Added `debug/91_checkpoint_block_dispatch.py`; local execution is pending. No Stage 91 pass is claimed yet.

**Product direction:** continue into the complete standalone transformer, conditioning, HyperFlow sampler/pipeline, video/audio VAEs, low-VRAM runtime and LoRA. Passing block tests are component validation only; end-to-end FL2VA generation remains the objective.


## 2026-12-13 — Stage 91 PASS / Stage 92 pushed

- Stage 91 passed against the actual GGUF: 47 blocks; layout counts 29 fused/dense/dense/dense, 16 fully factorised, one factorised/factorised/factorised/dense, one fused/dense/dense/factorised.
- Projection cases passed for blocks 1, 2, 3 and 46, including the variable factor ranks and hybrid FC2 rank 3072.
- Added `engine/transformer_block.py`, the first reusable standalone MiniMax-H3 HyperFlow transformer-block implementation. Projection, attention and RoPE backends are injected to keep quantized execution independent and testable.
- Added `debug/92_h3_transformer_block_contract.py`; synthetic contract test awaits local execution. This does not yet validate real checkpoint execution.
- Full target remains **MiniMax-H3 HyperFlow FL2VA**: complete multimodal transformer, conditioning, HyperFlow sampler, video/audio decoders, low-VRAM runtime, LoRA and end-to-end FL2VA generation.


## Stage 92 PASS / Stage 93 pushed

- Stage 92 synthetic integrated block contract passed on CUDA: 8 tokens, 56 × 128 attention geometry, [8,5376] finite output.
- Implemented logical-index-preserving `MiniMaxH3HyperFlowTransformer` stack with explicit dropped-block identity handling.
- Updated RoPE callback to accept explicit cosine/sine inputs.
- Stage 93 tests a three-position stack with two retained block positions and one identity position. Awaiting user execution.
- These are synthetic component checks. Actual GGUF tensor loading, full 47-block execution, multimodal input/output heads, conditioning, sampler, VAEs and end-to-end FL2VA generation remain ahead.


## Stage 93 PASS; Stage 94 real-checkpoint integration

- Stage 93 synthetic transformer stack passed on CUDA: 3 logical positions, 2 retained block positions, dropped identity index 1, 4 tokens, finite [4,5376] output.
- Reference inspection corrected AdaLN indexing: project distinct timestep embeddings, reshape the 18-way output to [timestep × 3 modalities, 6, hidden], then select packed token rows with `timestep_indices * 3 + token_tags`. The activation/projection dtype order now matches upstream.
- Added `runtime/h3_transformer_runtime.py`: loads real checkpoint BF16 norm/AdaLN tensors and binds checkpoint-driven QKV/output/MLP projections to the standalone transformer block. Uses noncausal SDPA and 3-axis RoPE. Quantized projections are streamed one at a time through the current reference dequantization loader.
- Added Stage 94 `debug/94_real_gguf_transformer_block.py` to run block 10 using actual GGUF weights, six packed tokens and two distinct timestep pairs. Awaiting user execution.
- Stage 94 will validate one real-weight block only. Full 47-block execution, packed text/video/audio preparation, token refiner, output heads, sampler, Qwen3-VL, VAEs and end-to-end FL2VA generation remain outstanding.


## Stage 94 PASS / Stage 95 Triton projection backend

- Stage 94 passed on the actual GGUF block 10: factorized Q/K/V/output/FC1/FC2, ranks 512/256/512/512/512/512, 6 tokens, finite [6,5376], 0.654 s, 70.64 MiB peak VRAM.
- Added standalone Q4_K/Q6_K fused decode+linear Triton kernels and routed CUDA dense/factorized checkpoint projections through them. CPU and unsupported quant types retain the reference fallback.
- Stage 95 validates all six real block-10 projections against reference GGUF dequantization. Awaiting result. Then Stage 96 will rerun the complete real block forward with Triton enabled.
- Full 47-block stack and end-to-end FL2VA generation remain outstanding.

## Stage 95 PASS / Stage 96 block integration

- Stage 95 passed for all six real block-10 projections through Triton: five Q4_K factor projections and one Q6_K factor projection. Max absolute error stayed below 1.91e-5; peak VRAM 65.82 MiB.
- Stage 96 reruns the complete real-weight block-10 forward with the Triton backend now active. Awaiting result.
- The full 47-block stack and complete FL2VA generation remain outstanding.

## Stage 96 PASS / Stage 97 full checkpoint inventory

- Stage 96 passed: complete real-weight block-10 forward through Triton, six tokens, output [6,5376] finite, 0.314 s, 22.52 MiB peak VRAM.
- Stage 95 separately confirmed all six real block-10 projections against reference dequantization (maximum absolute error below 1.91e-5).
- Stage 97 inventories dispatch layouts for all 47 GGUF blocks and verifies contiguous checkpoint indices. Awaiting local execution.
- Do not equate compressed GGUF indices 0–46 with the original 50-layer logical stack until dropped-layer mapping is confirmed.
- Full-stack execution and end-to-end FL2VA remain outstanding.

## Stage 97 PASS / Stage 98 real layout forwards

- Stage 97 passed: all 47 actual GGUF block indices 0–46 construct successfully. Layout counts are 29 fused/dense/dense/dense, 16 fully factorized, one factorized/factorized/factorized/dense, and one fused/dense/dense/factorized.
- Added Stage 98 to run complete real-weight Triton block forwards for blocks 0, 2 and 46, covering all layout families. Awaiting local execution.
- Contiguous GGUF indices do not establish the original 50-layer logical dropped-block mapping. Full transformer-stack execution remains gated on that mapping and a memory-bounded block streaming design.

## Stage 98 PASS / Stage 99 streamed checkpoint stack

- Stage 98 passed real GGUF block forwards through Triton for block 0 (fused/dense), block 2 (factorized with dense FC2), and block 46 (fused QKV with factorized FC2). All outputs [6,5376] were finite. Peak VRAM: 135.22, 75.37 and 135.22 MiB respectively; combined elapsed 3.063 s.
- Together with Stage 96, all four observed projection layout families have now passed complete real-weight block forward tests.
- Added Stage 99 to execute the 47 compressed checkpoint blocks in order while loading and releasing one CUDA block runtime at a time. This tests sequential execution and memory-bounded block streaming, not yet original 50-layer mapping or actual multimodal FL2VA inputs. Awaiting execution.

## Stage 99 PASS / Stage 100 mapping

- All 47 real GGUF checkpoint blocks executed sequentially and successfully on CUDA. Output [6,5376], finite; elapsed 22.281 s; peak allocation 135.22 MiB.
- This confirms compressed-block sequential execution with one CUDA block resident at a time, using synthetic six-token input only.
- Stage 100 addresses the unresolved mapping between the upstream 50 logical layers and the 47 stored checkpoint blocks. No identity-layer positions are assumed until source/checkpoint evidence establishes them.

## Stage 99 PASS

- All 47 stored GGUF blocks executed sequentially in order 0–46. Final output [6,5376], finite; elapsed 22.281 s; peak CUDA allocation 135.22 MiB.
- This is a synthetic six-token block-stack pass, not full multimodal generation.

## Stage 100 — integrate validated Triton attention

- The runtime still uses PyTorch SDPA although the standalone Triton online-softmax kernel has passed tests through 16384 tokens (BQ4/BK16). Integrate that kernel as the CUDA path with SDPA retained as reference/fallback, then test parity on a real GGUF block.
- Mapping warning: upstream source declares 50 layers and a configurable `dropped_blocks` list; the exact model config/list is not established by the public source code. The GGUF reader preserves tensor names, but contiguous indices 0–46 alone do not prove original logical mapping.


## Stage 100 — Triton attention runtime integration

- Added reusable `runtime/h3_triton_attention.py` with the previously validated SM75 BQ4/BK16 online-softmax kernel.
- Added selectable `attention_backend="sdpa"|"triton"` to `H3BlockRuntime`; SDPA remains default pending parity.
- Added `debug/100_real_gguf_triton_attention_parity.py` for full real block-10 output parity at 256 tokens, including max error, RMSE and VRAM.
- Upstream source confirms a 50-layer base configuration and configurable `dropped_blocks`, but does not establish the checkpoint's actual dropped list. The GGUF import path preserves tensor names. Exact logical mapping remains unverified pending the shipped config and conversion provenance.
- Awaiting Stage 100 local execution; no Triton runtime parity or end-to-end FL2VA pass is claimed.


## Stage 100 result

- Block 10 at 256 tokens completed with finite Triton output. Full-block SDPA/Triton max absolute error 0.125; RMSE 0.00049246. Peak allocation 142.23 MiB SDPA vs 147.48 MiB Triton.
- Not yet accepted as final parity: no output-scale normalization was reported and Triton peak was slightly higher. SDPA remains the default/reference.
- Stage 101 is pushed for 4096-token real block-10 comparison with normalized RMSE and peak-memory reporting.


## Stage 101 — real-block Triton attention parity: PASS

- Real GGUF block 10, 4,096 tokens, finite FP32 output.
- SDPA vs Triton: max absolute error 0.2265625; RMSE 0.0008484125; reference RMS 666.3441; normalized RMSE 1.27323e-6.
- Peak allocated VRAM: SDPA 2,059.41 MiB; Triton 2,143.41 MiB. Triton is numerically validated but uses 84 MiB more peak allocation in this run. SDPA therefore remains the default; Triton is selectable.
- Stage 102: stream all 47 real GGUF blocks with Triton attention at 128 tokens, checking finite outputs and peak VRAM. Awaiting local execution. This still does not constitute multimodal FL2VA generation.


## Stage 102 PASS — streamed full block stack; host RAM warning

- All 47 stored GGUF blocks passed sequentially with Triton attention at 128 tokens. Finite [128,5376] output; 52.606 s; peak CUDA allocation 183.89 MiB.
- Important: user reported system RAM at 15.7/15.9 GB. This is near exhaustion and blocks scaling toward full FL2VA until host-memory behavior is diagnosed. Low VRAM does not mean low total memory use.
- Stage 103 is pushed to report Windows system available RAM, process working set and private bytes at reader/index creation and every eight blocks. It will distinguish process-private growth from mapped/file-backed working-set pressure. No memory optimization is claimed yet.


## Stage 103 result / Stage 104 implementation

- Stage 103: all 47 blocks completed at 128 tokens with finite output in 42.025 s; peak CUDA allocation 183.89 MiB.
- System RAM increased from 11.36 GB used (4.50 GB available) to 15.35 GB used (0.51 GB available). The process working-set/private counters returned invalid 0.0 GB readings, so source attribution remains unresolved.
- Removed an unnecessary full-size CPU copy from the Triton GGUF projection path. The mapped tensor payload is now viewed by PyTorch and transferred directly to CUDA; Triton only reads it. This should reduce transient host-memory duplication.
- No further profiling-only test has been added. The change is awaiting validation during the next meaningful runtime execution; no RAM reduction or full FL2VA success is claimed yet.


## Stage 105 — standalone two-time schedule added

- Added `engine/schedule.py`: official canonical 4/6/8-step sigma grids, video/audio sigma shifts, and packed-row (t,r) planning with conditioning video/audio rows pinned as specified by the upstream recipe.
- The module is standalone and imports no Diffusers/HyperFlow runtime code. It rejects non-positive step counts and does not invent unsupported canonical grids.
- Still outstanding: timestep embedding, real packed multimodal latent inputs, transformer stack mapping, two-time Euler updates, and video/audio VAE decoding. This is a sampler foundation, not an FL2VA generation pass.



## Stage 106 — two-time timestep embedding implemented

- Added `engine/time_embedding.py`: Diffusers-compatible 256D sinusoidal projection (cos then sin), independent current/endpoint timestep MLPs (256 → 5376 → 16), and the HyperFlow gate blend (0.25).
- Output matches the existing block runtime's expected `temb [num_time_pairs,16]` contract. MLP weights are passed in explicitly; no unverified GGUF names are assumed.
- Remaining integration: resolve actual checkpoint tensor names/weight mapping, then feed packed latent/text rows into the transformer and connect the two-time Euler updates and VAEs. No generation pass claimed.


## Stage 107 — packed multimodal sequence assembly added

- Added `engine/packed_sequence.py` for explicit video/text/audio row scatter into one packed sequence, modality tags, RoPE position assembly, and modality output extraction.
- Layout must be a complete, non-overlapping partition of the packed sequence; no implicit padding or guessed order is allowed.
- Next integration work is to bind actual checkpoint input/context/refiner/output weights and connect packed rows to the streamed transformer stack and sampler. Still not an end-to-end generation pass.


## Stage 108 — modality projections added

- Added `engine/transformer_io.py` with video/audio/text input projections, optional text-refiner callback, timestep-conditioned final RMSNorm, and both modality output heads.
- Tensor dimensions follow the H3 architecture: video patch 96, audio 32, text context 5120, transformer hidden 5376, video output 96, audio output 32.
- Input/output weight binding remains explicit pending exact top-level GGUF tensor inventory. This is not yet a generation-ready transformer.


## Stage 109 — text token refiner implemented

- Added `engine/token_refiner.py`: two text-only transformer layers with Q/K RMSNorm, non-causal self-attention, SwiGLU, residual connections, and final RMSNorm.
- No RoPE or AdaLN is applied in the refiner, matching the H3 architecture. Quantized projections and attention are injected from standalone runtime callbacks.
- Tensor mapping and full pipeline integration remain outstanding.


## Stage 110 — modality Euler updates implemented

- Added `engine/sampler.py`: separate video/audio Euler updates with velocity and blend arithmetic, optional stochastic re-noising, and preservation of conditioning/reference rows.
- Video and audio schedules are passed independently; no shared-sigma assumption is made.
- Still outstanding: exact GGUF binding for model I/O/refiner weights, retained block-index mapping, VAE components, and orchestration into a runnable FL2VA pipeline.


## Stage 111 — H3 latent packing and rotary layout added

- Added `engine/layout.py`: video patchification and upstream-compatible packed row ordering/position coordinates for text, optional keyframe video conditions, channel-major audio and generated video.
- Rotary positions use float64 construction and preserve the reference temporal/spatial coordinate formulas before later casting for RoPE.
- FL2VA structural layout is now represented in standalone code. Remaining work is model tensor binding, actual text/VAE conditioning, logical transformer stack mapping, and runnable loop integration.


## Stage 112 — logical block mapping guard added

- Added `engine/block_mapping.py` to remap compact GGUF block namespaces to logical transformer positions from an explicit dropped-block list.
- Requires the exact 3 omitted positions for the 47-stored/50-logical layout; it intentionally refuses to guess them.
- Runtime stack assembly can now use the correct mapping once the checkpoint's dropped-block metadata is extracted.


## Stage 113 — packed transformer forward orchestrator added

- Added `engine/forward.py`, connecting input projections/refiner, packed layout, two-time embedding, RoPE, streamed block execution, final norm and both output heads.
- Uses an injected one-block-at-a-time callback and explicit compact-to-logical block mapping to avoid loading the complete stack at once.
- Actual checkpoint execution is still blocked on exact top-level GGUF tensor mapping and the dropped-block metadata. No local model execution has been claimed.


## Stage 114 — checkpoint I/O loader and streamed block runner

- Added `runtime/h3_model_loader.py` for strict top-level GGUF tensor binding (time MLPs, input projections, final norm and output heads), using unique suffix matches and expected logical shapes.
- Added `runtime/h3_streaming_runner.py` as the concrete one-block-at-a-time callback for the packed forward path.
- Local GGUF binding is not yet verified. The first integrated invocation must confirm actual tensor suffixes, dtypes and the model's dropped-block metadata before claiming runtime readiness.


## Stage 115 — FL2VA logical block map resolved

- Official FL2VA configuration confirms 50 logical layers with blocks 6, 21 and 22 dropped, leaving 47 stored blocks.
- The packed forward now defaults to that exact pruning map. Compact stored indices map sequentially to the retained logical positions.
- This is specific to the FL2VA partition; it is not the ref2va mapping.


## Stage 116 — GGUF tensor names corrected; token refiner bound

- Corrected top-level tensor lookup to the GGUF-native MiniMax-H3 names: video/audio patch projections, condition projection, proj_in/proj_out timestep MLPs, and final-layer norm/AdaLN/output heads.
- Added `runtime/h3_token_refiner_runtime.py` to bind and execute both GGUF text-refiner layers with quantized projections and SDPA/Triton attention.
- Exact local suffix and dtype validation is still required; this code has not yet been executed against the local GGUF.


## Stage 117 — initial video/audio noise streams added

- Added `engine/latents.py` for initial video latent noise, video patchification and channel-major stereo audio noise rows, using one generator in upstream draw order.
- This covers initial generated latents for the text-to-video/audio path; image/keyframe conditioning and VAE encoding remain separate.


## Stage 118 — FL2VA denoising loop wired

- Added `engine/generation.py` to drive the video/audio schedules, per-row two-time plans, packed transformer forward, and independent Euler updates.
- The loop streams each GGUF transformer block and runs the two-layer text refiner; generated video/audio rows are reshaped to VAE latent layouts after sampling.
- Uses MiniMax-H3's default blend Euler arithmetic. Optional stochastic re-noising is supported.
- Remaining: standalone Qwen text conditioning, video/audio VAE loading and decoding, and verification of the local GGUF top-level suffixes/dtypes. Not yet a complete output-generation pass.


## Stage 119 — Qwen3-VL-4B text conditioning connected

- Added `runtime/h3_text_conditioning.py` to apply the validated block-24 2560D → H3 5120D ClipProj calibration, including learned sink-token replacement.
- Reuses the existing custom llama-cpp capture through a callback; no unverified low-level binding access was invented.
- The result can now be passed directly as `text_condition` to the FL2VA denoising loop.


## Stage 120 — standalone LightVAE-Lite video decoder added

- Added a pure-PyTorch INT8 ConvRot linear and extended Triton online attention to 64D VAE heads.
- Added `runtime/h3_video_decoder.py`: 36-layer ViT3D decoder, one safetensors block resident at a time, 256px spatial tiles with overlap blending, and upstream temporal chunking.
- Targets the existing `models/vae/minimax_h3_lightvae_lite_vae_int8_convrot.safetensors`; no replacement VAE and no ComfyUI imports.
- Not yet executed against the local file. Checkpoint key/dtype compatibility, SM75 INT8 GEMM, frame count and visual output remain to be verified.


## Stage 121 — FP32 H3 audio decoder added

- Added `runtime/h3_audio_decoder.py` targeting the existing `minimax_h3_audio_vae_fp32.safetensors`.
- Implements the decoder-only BigVGAN stack in FP32, with the official per-channel latent statistics, 800-sample hop, and stereo-by-two-batch decode boundary.
- No audio checkpoint has been run through this standalone port yet; key compatibility, sample length and audible output remain unverified.


## Stage 122 — request geometry and settings added

- Added request geometry that aligns frame counts to the H3 VAE's 17n+5 cadence and derives video/audio latent lengths.
- Added editable local model paths and defaults in `management/settings.py`, plus runtime dependencies in `requirements.txt`.
- Uses the existing custom Qwen3-VL-4B block-24 llama-cpp build; standard llama-cpp wheels are not substituted.


## Stage 123 — complete generation orchestration wired

- Added `engine/pipeline.py`: prompt callback → packed FL2VA denoising → release DiT GGUF memory → video VAE decode → audio VAE decode.
- Added `runtime/h3_media_writer.py` for final H.264/AAC MP4 muxing from decoded CPU tensors.
- The complete code path is now assembled, but it has not yet been executed against the local checkpoints. Do not treat this as a verified generation pass until the first integrated run succeeds.


## Stage 124 — integration hardening

- Preserved fractional float64 RoPE coordinates and aligned FP32 modality projections to the BF16 packed transformer stream.
- Prevented RoPE from promoting DiT/VAE activations to FP32.
- Corrected text-refiner GGUF tensor names and split/fused QKV dispatch.
- Added custom monotonic sigma schedules, non-positive-step rejection, progress/cancel callbacks, and decoded frame/sample count validation.
- These are static implementation corrections; the local full pipeline remains unexecuted.


## Stage 125 — bounded decode and cancellation

- Added cancellation checks inside the streamed DiT and both VAE decoders, plus progress callbacks for denoising/video layers/audio resblocks.
- MP4 output streams one converted frame at a time to avoid a second full-video RGB allocation.
- Final frame/sample counts are checked against the derived request geometry.


## Stage 126 — first/last keyframe conditioning wired

- Added the separate metadata-bearing `lightvae-lite-h3-encoder.safetensors` runtime. It reconstructs retained/pruned residuals from checkpoint metadata and streams FP16 modules to CUDA, one at a time (128 px tiles, 64 px overlap).
- Added first/last image resize/crop, 24-channel keyframe encoding, condition-noise augmentation (0.999), and packed first/last anchor rows. The default encoder mode is posterior mean; sampling can be selected in settings.
- Added native Qwen3-VL block-24 capture via the custom llama-cpp `llama_get_layer_output` binding and automatic ClipProj projection when the caller does not supply a custom text conditioner.
- Keyframe and Qwen conditioning paths are now wired into the generation pipeline. Still **unverified** against the user's local encoder checkpoint and full FL2VA execution; no end-to-end pass is claimed.


## Stage 127 — progress and cancellation hooks

- Pipeline now reports stage transitions, each streamed transformer block, denoising steps, VAE layer/resblock progress and MP4 frame progress.
- Cancellation is checked between stages, transformer blocks, keyframe encoder layers, VAE decode units and output frames. Partial MP4 output is removed on abort/failure.
- These are runtime/UI integration hooks; they do not indicate that a local end-to-end generation has passed.


## Stage 128 — generation-to-MP4 wrapper

- Added `generate_h3_fl2va_to_file` to connect the complete generation pipeline with the streaming MP4 writer.
- Supports mux-frame progress and cancellation. The tensor-returning generation API remains available.
- End-to-end local execution is still pending; this API addition is not a test pass.


## Stage 129 — 22-frame end-to-end smoke test: BLOCKED / FIX PUSHED

- User's 512×288, 22-frame, one-step run completed Qwen conditioning and transformer loading, then entered denoising.
- Triton JIT failed because BF16 PTX instructions require SM80+, but the GTX 1650 is SM75.
- Fixed the Q4_K/Q6_K Triton GEMM boundary to pass FP32 activations into the kernels and cast results back to the source dtype.
- Awaiting rerun of the same smoke test. The full FL2VA pipeline has not passed yet.


## Stage 130 — SM75 attention BF16 JIT fix pushed; awaiting validation

- Stage 129's GEMM FP32 input fix did not eliminate the BF16 PTX failure during denoising.
- Identified the remaining source in Triton attention: BF16 Q/K/V and output pointers. The kernel now receives FP32 Q/K/V and writes FP32 output; the result is cast back to the original dtype outside Triton.
- Awaiting rerun of the same 512×288, 22-frame, one-step test. No end-to-end pass is claimed.


## Stage 131 — live smoke-test progress and read-only GGUF warning

- Updated `test.py` to report compact transformer progress every four stored blocks (plus the first and last), including step, stored/logical block indices and elapsed time. The pipeline already exposed this callback; the smoke test now wires it to visible output.
- Scoped suppression of PyTorch's non-writable NumPy warning to the exact GGUF mmap conversion in `runtime/h3_triton_gemm.py`. The source is deliberately read-only and is copied to CUDA before kernel use; no code writes through the CPU tensor. This avoids recreating a potentially multi-gigabyte host copy just to silence the warning.
- These are observability/warning-handling changes only. The current local generation result is still pending; no end-to-end pass is claimed.


## Stage 132 — Krea-style Windows working-set trimming

- Confirmed the exact Krea 2 reference: `LOWVRAM_OPTIMIZATION.md` section 2.6 and Krea `engine/krea_dit.py`. Krea calls Windows `psapi.EmptyWorkingSet` after every configured number of completed transformer blocks (default 7) and at the end of each 28-block stack. It deliberately does **not** call `torch.cuda.empty_cache()` or `gc.collect()` in the block hot loop.
- Ported the same distinct memory helper to H3 as `runtime/h3_working_set.py`, with Windows working-set before/after measurements. It does not touch CUDA allocator state, the GGUF reader/index cache, or block weights.
- Added `WORKING_SET_TRIM_BLOCK_INTERVAL = 7` in settings and wired it into the streamed H3 block runner. H3 trims after each configured interval and at the end of each 47-stored-block transformer pass (including every denoising step), reporting compact JSON RAM before/after.
- This is a host resident-working-set reclaim request, not a guarantee of lower committed RAM or VRAM. Runtime effectiveness on this H3 workload remains to be measured.

- The IDE-run `test.py` exposes `TRIM_BLOCK_INTERVAL = 7` at the top; edit it to compare different positive intervals without modifying runtime files. The selected value is applied to the pipeline settings before generation and printed as a config event.


## Stage 133 — first complete FL2VA smoke-test result

- User completed the 512×288, 22-frame, one-step smoke test end to end: Qwen conditioning, transformer load, all 47 stored blocks, video decode, audio decode and MP4 mux succeeded. Total elapsed 352.3 s; denoising 326.5 s; audio decode 23.3 s; output duration 0.917 s; 22 decoded frames; audio `[1,2,29600]` at 32 kHz.
- This establishes a successful plumbing/output pass only. The custom one-interval `(1.0, 0.0)` smoke schedule is not a canonical quality preset and does not validate normal 4/6/8-step generation quality.
- Output was written to the model installation's global `settings.OUTPUT_ROOT`, which is not the test project's desired location. Updated `test.py` so its editable `OUTPUT_DIR` defaults to a `videos` folder beside the test script; it reports the resolved directory at startup.
- Performance is not accepted: one 47-block denoising pass took 326.5 s. Next optimization work must profile quantized weight transfer/decode, projection GEMM, attention and block dispatch separately, then target the dominant cost without adding synchronization to the hot path.


## Stage 134 — SwiGLU ordering correction (verification outstanding)

- Added a shared [gate, value] SwiGLU helper to the transformer and token refiner.
- The initial ordering decision was based on the separate LowVRAM-MiniMax-H3 repository, which uses a different GGUF. That is not sufficient evidence for HyperFlow H3. HyperFlow's own FC1 ordering still needs independent verification against its checkpoint/conversion source.
- The helper unit test verifies only the chosen operation, not the checkpoint-specific ordering.
- User reports the one-step run no longer produces pure noise. Visual quality and the correctness of this ordering remain unconfirmed.


## Stage 135 — LightVAE-Lite spatial RoPE tile correction

- User reports visible spatial tiles in HyperFlow's decoded video; the VAE in the separate LowVRAM-MiniMax-H3 project decodes smoothly.
- Found a concrete implementation difference: the working H3 video decoder uses 2D spatial RoPE over (height, width), while HyperFlow's decoder had included time and used 3D RoPE coordinates for every spatial tile.
- Updated HyperFlow runtime/h3_video_decoder.py to use 2D spatial IDs and two-axis RoPE. Kept its own checkpoint loading, INT8 ConvRot layers, tile blending, and temporal chunking intact.
- Commit: 5afd11c. Validation pending; the next user decode determines whether this removes the visible tile boundaries.

## Stage 136 — demo UI ready; longer-run test pending

- Finished the standalone Flask `demo_app.py` interface and added Flask to `requirements.txt`.
- Defaults are set to the diagnostic prompt “A woman with blonde hair looks at the camera.”, 512×288, 39 frames, and one explicit diagnostic sigma interval `(1.0, 0.0)`. The official 4/6/8-step schedules remain selectable and unchanged.
- UI includes all generation inputs, optional first/last frame uploads, live HH:MM:SS elapsed time, total transformer-block progress, stage reporting, cancel, and embedded MP4 playback.
- No local UI or generation test is claimed yet. User validation of the 39-frame render and elapsed time is pending.


## Stage 137 — live ETA added

- The demo monitor now shows elapsed time and a live transformer ETA. ETA timing begins at the first completed block and updates from the observed block rate, excluding pre-denoising setup.
- The estimate is shown only while transformer blocks remain; it clears when denoising finishes so it is not mistaken for a whole-pipeline ETA during VAE decode/mux.
- Pushed to main. Local UI validation is pending.

## Stage 138 — read-only transformer block layout focus diagnostic

- Added `debug/104_block_layout_focus.py` to inspect the actual HyperFlow GGUF projection layouts for stored blocks 8–22, with all-block layout groups for comparison.
- Reports dense/factorized modes, quantization types, low-rank ranks and packed projection MiB. Uses GGUF metadata/read-only mapped tensor sizes only; it does not dequantize weights, allocate CUDA tensors, instantiate transformer blocks, or alter generation/runtime code.
- This is intentionally separate from an active generation run. Run it after the current generation finishes; its result will show whether the consistently faster middle blocks have smaller/factorized projection workloads.
- No sampler, transformer, VAE, text encoder, or running-generation code was changed.


### Krea-inspired runtime branch — baseline confirmed (2026-12-13)

- Created `feature/krea-low-vram-runtime` from `main` at `e8307755137c1dd112e4059afb787c25ae7b165e`; `main` remains unchanged.
- User-confirmed 4-step 512×288 generation produced good video quality and completed 188/188 transformer block executions in 2,257.5 seconds (37m 37.5s).
- Video decoding began at 2,257.7 seconds; audio decoding began at 2,302.6 seconds. This is the before-optimization generation baseline.
- Next development targets Krea-style persistent GGUF reader lifetime, bounded projection staging, CUDA-resident activations and controlled block cleanup, adapted to HyperFlow's Q4_K/Q6_K Triton kernels and factorized projections. Preserve current model math and good output.
- No new broad test sequence: reuse prior quantized GEMM parity results and perform focused validation of the changed path, followed by a generation comparison.


### Krea runtime port — first implementation (2026-12-13)

- Inspection confirms the GGUF reader lifecycle was already correct: `engine/pipeline.py` opens one reader and retains it with its tensor map across all denoising steps, releasing it after denoising. No reader-lifecycle rewrite is needed.
- Implemented 128-row bounded projection staging in `runtime/h3_triton_gemm.py`. Each Q4_K/Q6_K projection now transfers one packed output-row tile at a time rather than copying/transferring the full packed matrix on every call. The existing Triton quant decode math and factorized projection dispatch are preserved.
- Commit: `cf757449e1de751401bd94bc58f2fba00e2c802d`.
- Status: awaiting focused local validation; no claim of parity or speedup yet. Next validation should exercise existing Q4_K and Q6_K projection paths, then one 512×288 4-step generation if parity passes.
- Confirmed baseline: good-quality 512×288 video, 4 steps, 188/188 transformer blocks, denoising 2,257.5 seconds.

- Added focused parity test `debug/105_tiled_triton_gemm_parity.py` for representative Q4_K and Q6_K projection paths; it compares the tiled Triton result with GGUF reference dequantization and emits compact JSON. Run this once before the full-generation comparison. Commit: `cfdefc26f65f2364ee49e05c79cb72e4da4c331e`.


## Krea-style runtime — metadata lifetime implementation (2026-12-13)

- Removed the entire `debug/` directory from the feature branch. Future focused validation, only when needed, belongs in `test/`. No repeated tiling micro-tests.
- Confirmed the GGUF reader/tensor map already remain alive across all denoising steps.
- Implemented lazy per-stored-block `H3BlockDispatch` caching in `H3StreamingBlockRunner`. Metadata and mmap-backed TensorRefs now persist across denoising steps instead of being reconstructed for every block execution.
- `H3BlockRuntime` receives the cached dispatch, but active-block auxiliary weights are still materialized for the current execution only; projection payloads remain mmap-backed and are not globally copied to CUDA.
- Commits: `7be4626`, `115c3f4`.
- Status: code pushed; local hardware validation not yet performed. No performance gain claimed.


## Krea-style runtime — host auxiliary reuse (2026-12-13)

- Added a persistent host-side cache for each block's small shared BF16/F32 auxiliary tensors, attached to its cached metadata dispatch.
- Each auxiliary is decoded/copied from the GGUF mapping once per generation, then reused across denoising steps. Only the active block's copy is transferred to CUDA; GPU block weights remain short-lived.
- Large quantized projection matrices are not cached as decoded host matrices and remain mmap-backed.
- Commits: `1e2686d`, `739e624`.
- This removes repeated host-side auxiliary conversion/allocation, but performance impact is unmeasured. No local validation is claimed.


### Krea-style runtime — reusable projection staging buffer (2026-12-13)

- Replaced per-tile CUDA tensor allocation in `triton_linear()` with one bounded scratch allocation per projection call. CPU tiles are copied into the reusable buffer and consumed in stream order by the unchanged Q4_K/Q6_K Triton kernels.
- Scratch memory is local to each invocation; no cross-call shared buffer or full-weight GPU cache was introduced. Sampler, transformer, quantization math and tile geometry are unchanged.
- Commit: `e41bec0d4d53897a69ae8d88c083bf7a016f215a`.
- Status: pushed; local CUDA validation and full-generation comparison pending. Performance impact remains unmeasured.


### Krea-style runtime — cross-step activation cleanup and in-place sampler update (2026-12-13)

- The denoising loop now deletes the previous transformer output immediately after updating both modalities, before constructing the next step's packed transformer activations. This releases the previous packed hidden state and velocity tensors earlier.
- Added opt-in in-place latent updates and enabled them only in the generation loop. It avoids cloning full video/audio latent-row tensors each step while preserving conditioning rows; external callers retain the original non-mutating default.
- Sampler arithmetic and schedules are unchanged. Hardware validation remains pending.
- Commits: `d6bc590`, `44aa8b0`.

### Krea-style runtime — ETA, token-refiner compatibility and activation lifetime (2026-12-13)

- The live ETA now uses a rolling average of the last eight transformer block intervals and the global completed/total count.
- Restored compatibility for token-refiner auxiliary loading after introducing the persistent transformer-block host cache: cache is optional for one-time token-refiner weight materialization.
- Previous-step transformer outputs are released before the next denoising pass; generation uses in-place latent updates while preserving the sampler's non-mutating default for other callers.
- Commits: `a13f219`, `2cc8c33`, `d6bc590`, `44aa8b0`.
- Hardware validation and performance comparison are pending.

### Krea-style runtime — native-dtype Triton projection buffers (2026-12-13)

- Quantized projection inputs are no longer copied into full FP32 activation buffers. Triton loads the original activation dtype and converts values to FP32 inside the kernel for accumulation.
- Projection outputs are stored directly in the activation dtype after FP32 accumulation, eliminating the full FP32 output allocation and subsequent cast.
- Commits: `06c40eb`, `7237b13`. Quantization and model math are unchanged; hardware validation remains pending.

- Hardware guard: native BF16 projection buffers are enabled only on SM80+; SM75/GTX 1650 keeps the known FP32 staging path for compatibility. Commit: `de1321d`.


### Stage 137 — transformer block progress visibility
- Added a block-start callback across `engine.pipeline` → `engine.generation` → test/Studio consumers. This exposes the current block before its expensive execution begins.
- `test.py` reports `block_start` and then the existing completion `progress` event. Studio keeps completed count separate from the currently running global block.
- This fixes the misleading idle display during a long block; it does not claim to accelerate transformer execution. No hardware benchmark was run for this UI/callback-only change.

- Added root `app.py` launcher; both `python app.py` and `python demo_app.py` start the same Studio with active transformer-block progress.


### 2026-12-13 — projection performance regression rollback

- Reverted the branch's 128-row tiled Triton projection implementation to the known pre-branch full-projection transfer/kernel path. The tiled path issued one kernel launch per output-row tile and was not benchmarked as faster on the GTX 1650.
- Preserved generation math, sampler, schedules, and live block-start progress. This is a rollback of an unvalidated performance change, not a claim that the overall Krea-style runtime is now optimized.
- Full-projection staging may increase VRAM use; hardware validation is still required.


### 2026-12-13 — avoid repeating text refiner every denoising step

- `engine/generation.py` now caches the first H3 token-refiner output and reuses it across all denoising steps. The refiner depends on projected text context, not the changing video/audio timestep, so repeating both quantized refiner blocks per step was unnecessary.
- This is an execution-work reduction, not a kernel micro-optimization. No generation speedup is claimed until measured on the GTX 1650.


## Video decoder temporal RoPE shape correction

- Fixed a video-decoder failure where spatial RoPE coordinates covered only `H*W` tokens while the decoder hidden sequence contained `T*H*W` tokens plus five learned/register suffix tokens.
- The decoder uses spatial-only RoPE, so the `H*W` coordinate grid is now repeated for each temporal latent slice in `[T,H,W]` flattening order. A runtime assertion checks that RoPE and hidden token lengths agree before transformer blocks execute.
- This addresses the reported 22-frame failure (`1797` versus `261` tokens) after denoising completed. The code change is pushed, but hardware validation is still required; do not treat decoding as verified until the user runs it.


### 2026-12-13 — single-pass AdaLN modulation per transformer block

- Changed `MiniMaxH3HyperFlowBlock` to calculate the six selected AdaLN modulation tensors once per block invocation and reuse them for both attention (MSA) and MLP phases.
- Previously, the identical AdaLN linear projection and packed-row selection were executed twice per block. The revised path preserves the same weights, timestep/modality indices, modulation values and sampler/model math; it removes only the duplicate projection/selection.
- This is a focused compute reduction. No GTX 1650 speedup or end-to-end validation is claimed until the user's next run.


### 2026-12-13 — disable destructive Windows working-set eviction

- Investigated the 39-frame progress trace: the physical-to-logical block jump at stored block 21 is expected because logical blocks 21 and 22 are dropped; it does not explain the sustained slowdown.
- Found that `psapi.EmptyWorkingSet` was called after every seven stored blocks. Windows can evict resident file-backed pages as well as private pages. The observed trim from 706 MiB to 1 MiB is consistent with evicting the resident GGUF mmap pages, forcing later Q4_K/Q6_K projection reads to fault pages back from disk.
- Added an explicit `WORKING_SET_TRIM_ENABLED` switch and disabled automatic trimming by default. The trim helper and cadence remain available for controlled future use, but the streaming runner will not call `EmptyWorkingSet` unless explicitly enabled.
- This is a code-level root-cause candidate supported by the trace and implementation, not yet a measured speedup. Validate with the same 39-frame request and compare block timings after the change. No transformer math, quantization, attention, sampler, or schedule changes.


### 2026-12-13 — pressure-aware Windows memory priority

- Transformer denoising temporarily requests LOW process memory priority on Windows, allowing the OS to reclaim this process's resident pages earlier during system-wide RAM pressure.
- The setting is restored after denoising. Forced periodic `EmptyWorkingSet()` remains disabled to avoid indiscriminately evicting mmap-backed GGUF pages.
- This is not a memory limit; system responsiveness and generation speed still require local validation.
