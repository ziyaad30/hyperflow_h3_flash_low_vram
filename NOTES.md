# MiniMax-H3 HyperFlow FL2VA Low-VRAM — Project Notes

## Assistant workflow rule — mandatory

- Do not ask the user to run terminal commands unless explicitly requested. When Git operations are requested, provide Windows CMD commands.
- Handle repository inspection and edits directly through the available GitHub/tools workflow.
- Only request local execution when an actual hardware validation is necessary; provide a focused test script and compact expected output.


## Goal
Build a standalone, low-VRAM implementation of the actual HyperFlow H3 Flash **FL2VA 13.7B** model, using its `fl2va_gguf/minimax_h3_fl2va_hyperflow_flash_14b-Q4_K_M.gguf` checkpoint. Independently implement the loader, transformer, quantized execution and generation pipeline.

## Workflow
- Work one testable step at a time.
- Put any genuinely necessary, focused validation scripts in `test/`. Do not create or use a `debug/` directory.
- Reuse existing results. Avoid repeated micro-benchmarks and broad test ladders; request only focused validation needed for an implementation change.
- Update `NOTES.md` and `BETA.md` as discoveries and test results arrive.
- Never claim a local test passed unless the user ran it and supplied the result.

## Local model paths
- FL2VA HyperFlow H3 Flash GGUF: `C:\\Users\\User\\PycharmProjects\\pythonProject\\models\\diffusion_models\\minimax_h3_fl2va_hyperflow_flash_14b-Q4_K_M.gguf`.
- This is the user's canonical local checkpoint path. Debug scripts should use it as their default; do not require command-line path arguments for normal use. Only ask for another path if this location changes.

## Target hardware / environment
- NVIDIA GeForce GTX 1650, 4 GB VRAM (Turing, SM75).
- Windows, 16 GB system RAM.
- Python environment: `wan_312_triton32`; Python 3.12; PyTorch 2.9.0+cu126; Triton 3.2.0.
- Validate the actual runtime with debug scripts; do not assume every dependency is present.

## Model facts to verify against the downloaded checkpoint
- Target is FL2VA, not REF2VA.
- GGUF: Q4_K_M overall label with selective tensor types (including Q6_K and BF16/F32 tensors); inspect actual tensor types, never assume uniform quantization.
- Reported FL2VA structure: 47 retained transformer blocks, hidden size 5376, 56 heads, head dimension 128.
- Reported QKV projection shape [5376, 21504]; attention output [7168, 5376]; MLP fc1 [5376, 28672]; MLP fc2 [14336, 5376].
- Factorised AdaLN projection reported rank 16; inspect actual tensor names and shapes.
- Companion Qwen3-VL text encoder and separate video/audio VAEs are required for full generation; identify existing local files before asking for downloads.
- First generation milestone: text-to-audio-video. Image conditioning (I2V / first-last-frame) follows after T2VA baseline.

## Architecture and implementation constraints
- Standalone runtime: no ComfyUI dependency and no HyperFlow Python runtime dependency. HyperFlow source is a reference for architecture and algorithms.
- Build from the actual FL2VA GGUF checkpoint, not an unrelated original H3 checkpoint.
- Optimize for 4 GB VRAM / 16 GB RAM; measure VRAM, system RAM, disk activity and elapsed time.
- Prefer Triton over xformers. TorchCompile is optional, never required.
- GTX 1650 is SM75: do not rely on Ampere-only INT8/FP8 paths.
- Investigate fused GGUF dequantization + GEMM for Q4_K/Q6_K on SM75.
- No `.pt` files or intermediate latent debug writes; keep diagnostic disk writes disabled.
- Do not hard-code or cap the inference step count; reject zero steps only. Follow model/scheduler semantics.
- Target up to 20 seconds at 24 FPS, default 512x288. Published examples may have a lower maximum; test and document actual supported frame geometry/duration rather than assuming 20 seconds works.
- Preserve audio and video output paths.

## LoRA requirement (from project start)
- Support compatible MiniMax-H3 LoRA adapters, configurable per-adapter strength and multiple adapters.
- Keep base quantized GGUF weights unchanged; apply LoRA as a separate low-rank contribution to the logical projection.
- Map adapter keys to the original logical layer names, including any HyperFlow factorised layers; do not mistakenly target factor factors independently.
- Validate real adapter tensor names, shapes, alpha/rank conventions and dropped-block mapping before claiming compatibility.
- Include load, enable/disable, strength adjustment and unload. Test numerics before adding UI controls.

## Known HyperFlow transformer observations
- Two-time conditioning uses `endpoint_time_embedder`; embedding combines t and endpoint r.
- Dropped blocks are identity operations.
- Low-rank linears are represented by down/up projections with rank padding.
- Feed-forward execution supports token chunking.
- Transformer forward has an `apply_lora_scale` hook; this is a useful reference, not proof that arbitrary LoRA files work in our standalone GGUF engine.
- HyperFlow's INT8/Hadamard path and FP8 GEMM options are distinct from our GGUF Q4_K/Q6_K execution path.

## Development rules
- Keep test output compact and copy/paste friendly.
- Make each debug script independently runnable from the repository root or by PyCharm.
- Avoid unnecessary downloads; inspect files already present on the user's machine.
- Do not overwrite these notes with temporary test output. Record durable findings in the appropriate sections.

## Implementation approach: our own engine, Diffusers as a reference

The HyperFlow project is built around Hugging Face Diffusers' `MiniMaxH3Transformer3DModel`, but this project must not depend on Diffusers at runtime. We will implement the required architecture and execution path ourselves in ordinary PyTorch plus custom Triton/CUDA kernels where measurements justify them. This follows the standalone-engine approach used for the Krea 2 work: inspect the reference implementation, understand tensor shapes and math, then implement and test our own modules.

Primary reference inspected:
- HyperFlow transformer: https://github.com/Video-Rebirth/hyperflow-h3-flash/blob/main/src/hyperflow_h3_flash/transformer.py
- The file explicitly states that its forward implementation is derived from Diffusers' `models/transformers/transformer_minimax_h3.py`.
- HyperFlow project third-party notices: https://github.com/Video-Rebirth/hyperflow-h3-flash/blob/main/THIRD_PARTY_NOTICES.md
- HyperFlow source is an architecture/algorithm reference only. Preserve applicable Apache-2.0 attribution and license notices when using or adapting code; do not copy code without checking the relevant notices.

### What the inspected HyperFlow transformer tells us

1. **Base model and configuration**
   - Base architecture is MiniMax-H3's joint audio/video transformer.
   - HyperFlow constructs the base transformer from config values such as attention heads, head dimension, hidden size, layer count, FFN size, video/audio channels, patch size, text dimension, RoPE settings and normalization epsilons.
   - The constructor defaults are not authoritative for our checkpoint. Read the actual model config and GGUF metadata, then instantiate dimensions from those values.
   - The reference exposes a transformer output containing both video and audio predictions.

2. **Two-time conditioning is mandatory**
   - Each model evaluation uses a current timestep `t` and endpoint timestep `r`; this is not an ordinary single-timestep H3 forward.
   - HyperFlow adds an `endpoint_time_embedder` alongside the base `time_embedder`.
   - Its embedding rule is `temb = emb_t + hyperflow_gate * (emb_r - emb_t)`; the inspected source default gate is 0.25, but read the actual config rather than hard-code it.
   - The endpoint tensor must match the current timestep tensor shape. Missing endpoint conditioning is an error.
   - The generation schedule must produce the correct `(t, r)` pairs and map each packed sequence row to its pair. We must inspect the schedule implementation and checkpoint config before implementing the sampler.

3. **Dropped transformer blocks**
   - Configured dropped block indices are replaced by identity operations. They have no block weights in the compressed model.
   - Do not create/load missing weights for these blocks or shift the remaining block indices. Preserve original logical indices for GGUF and LoRA key mapping.
   - Verify the dropped-block list from the actual checkpoint/config.

4. **Factorised low-rank projections**
   - Configured linears can be stored as `<logical_name>.down.weight` and `<logical_name>.up.weight`, representing `up(down(x))`.
   - The reference zero-pads ranks to a multiple of 64 for aligned GEMMs; the zero padding does not change the mathematical function.
   - Read each layer's actual rank and tensor dimensions from the checkpoint. Do not assume all low-rank layers share one rank.
   - This factorisation is part of the compressed base model. It is distinct from optional user LoRA adapters. Keep the logical projection identity available so adapters can target the intended original layer.

5. **Transformer forward data flow**
   - Build rotary embeddings from 3-axis position IDs.
   - Project video latent tokens with `proj_in`, audio latent tokens with `audio_proj_in`, and text context with `context_embedder`; pass text through the token refiner.
   - Pack text, video and audio embeddings into one joint sequence using their respective index tensors.
   - Compute two-time embeddings, then derive per-row AdaLN indices from timestep-pair indices and modality token tags.
   - Run the retained transformer blocks over the packed sequence.
   - Apply output normalization and split predictions back into video and audio streams using the original modality indices.
   - Validate every input/output shape and index convention against the actual model config and the reference base transformer before coding the full forward pass.

6. **Memory-bounding execution**
   - HyperFlow chunks the feed-forward network along the token axis because the expanded SwiGLU activations are too large to materialize for long clips.
   - Its optional block chunking computes token-wise normalization/modulation/projections in slices, while attention still operates over the full query/key/value sequence.
   - These are optimization strategies, not changes to the model's intended math. Our implementation must compare chunked and unchunked outputs on small tensors before relying on chunking.
   - Do not copy the reference chunk sizes as fixed limits. Benchmark suitable chunk sizes on the GTX 1650 and 16 GB RAM machine.

7. **Quantization distinction**
   - The inspected HyperFlow transformer optionally replaces selected linears with its own `int8_convrot` W8A8/Hadamard-rotated implementation.
   - That is NOT our GGUF Q4_K_M/Q6_K execution path. Do not use their INT8 path as evidence that our GGUF tensors are loaded or computed correctly.
   - Our loader must inspect each GGUF tensor's own quantization type, dimensions, layout and stored byte count. Implement and validate Q4_K/Q6_K decoding/GEMM independently; leave BF16/F32 and other tensor types on correct dtype paths.
   - Any optimization must preserve a reference dequantized-matmul path for numerical comparisons.

### LoRA design requirement

- Support compatible MiniMax-H3 LoRA adapters as a first-class engine feature, not a late UI patch.
- Keep the GGUF base weights immutable. Compute the adapter contribution separately and add it to the base logical projection result, with adapter scale/alpha handled according to the adapter format.
- Support multiple adapters, per-adapter strengths, enable/disable, strength changes and unload.
- Resolve adapter keys against the original logical projection names and dimensions. Correctly account for HyperFlow factorised base linears and dropped block indices; do not attach adapters to arbitrary `.down` or `.up` factors unless the adapter format explicitly defines that mapping.
- Inspect actual available MiniMax-H3 LoRA files/formats before promising compatibility. Validate key mapping, rank, alpha, orientation, dtype and output numerics using small synthetic and real adapter tests.
- The reference's `apply_lora_scale` decorator and `attention_kwargs` hook demonstrate a Diffusers-side scaling mechanism only; they do not establish compatibility with every standalone LoRA format.

### Standalone implementation boundaries

- No imports from `diffusers`, `hyperflow_h3_flash`, or ComfyUI in the production engine.
- Reference code may be inspected and used to understand algorithms; our runtime owns its model classes, GGUF reader, tensor mapping, kernels, scheduler/step logic, conditioning and audio/video decode path.
- Keep the implementation modular enough to test: GGUF metadata/tensor inventory; quant decode; linear/GEMM; embeddings and RoPE; individual transformer block; packed multimodal forward; two-time schedule; text conditioning; video/audio VAE; end-to-end generation.
- Build no large integrated pipeline until its component contracts and tensor shapes are verified.
- Use small synthetic tensors for mathematical tests, then checkpoint tensors, then progressively larger real shapes. Report max/mean error, dtype, elapsed time, peak VRAM and system RAM where relevant.
- The user runs each pushed diagnostic locally and supplies the output. Never report local hardware tests as passed until that output is received.

## Staged development plan

**Stage 0 — Environment and assets**
- Run `debug/00_environment_check.py`; record actual Python, PyTorch, CUDA, Triton, GPU and memory information.
- Locate the downloaded FL2VA GGUF and identify existing text encoder, tokenizer, video VAE, audio VAE and config assets before requesting further downloads.

**Stage 1 — Checkpoint forensics**
- Add a compact GGUF inspection script: file integrity, metadata, tensor count, tensor names, dimensions, quant types, byte sizes and summary counts by type.
- Compare actual metadata with the reported 47 retained blocks / 5376 hidden size / 42 heads / 128 head dimension and the reported projection shapes. Actual checkpoint wins over prior reports.
- Identify all factorised layers, dropped blocks, endpoint embedder tensors, modality projections, output heads and normalization tensors.
- No transformer implementation until this inventory is understood.

**Stage 2 — Quantized tensor correctness**
- Test GGUF parsing and tensor byte offsets without loading the entire model into VRAM.
- Implement CPU/reference dequantization for every encountered quant type, beginning with Q4_K and Q6_K.
- Compare decoded values against a trusted GGUF implementation or known-good reference.
- Test matrix multiplication against dequantize-then-PyTorch matmul, first CPU then CUDA/Triton where supported.
- Record error, throughput, peak VRAM and RAM. Keep a fallback reference path.

**Stage 3 — Primitive model operations**
- Validate dtype conversions, RMS/LayerNorm variants, RoPE, timestep embeddings, AdaLN modulation, low-rank linear execution, attention projections and SwiGLU.
- Verify each operation against the reference equations and small PyTorch implementations.
- Test chunked operations for numerical equivalence within documented tolerance.

**Stage 4 — Transformer block and multimodal forward**
- Reconstruct one retained block from actual tensor names/shapes; test each sub-operation before full block execution.
- Add dropped-block identity behavior without changing original indices.
- Implement packed text/video/audio token layout and modality index handling.
- Implement two-time `(t, r)` conditioning and verify row-to-time-pair mapping.
- Validate one block, then multiple blocks, then the complete transformer forward on small synthetic inputs.

**Stage 5 — Conditioning, schedule and VAEs**
- Inspect and implement the required Qwen3-VL text-conditioning path and tokenizer based on existing local assets and exact model requirements.
- Reconstruct the HyperFlow two-time schedule and token/position construction from source/config.
- Inspect video and audio VAE architectures/checkpoints independently; implement low-memory loading and decoding.
- Preserve separate audio/video output and muxing.

**Stage 6 — Generation and optimization**
- Establish a minimal correct T2VA generation path before performance optimization.
- Add CPU/GPU block streaming/offload and Triton kernels only after correctness baselines exist.
- Measure SSD activity and avoid pathological reload patterns; keep VRAM/RAM bounded.
- Test the default 512x288 at 24 FPS, then progressively test duration/frame geometry. User target is up to 20 seconds; published source examples indicate lower limits, so do not claim 20-second support until tested.
- No hard-coded inference-step count or cap; reject zero steps only.

**Stage 7 — LoRA and image conditioning**
- Add and test MiniMax-H3 LoRA compatibility against real adapter files, including multiple adapters and independent strengths.
- After the T2VA baseline is stable, implement FL2VA image conditioning (first frame / first-last frame as supported by the actual pipeline).
- Do not let image conditioning or LoRA destabilize the baseline T2VA path.

**Stage 8 — UI and beta**
- Only after engine APIs and end-to-end generation are stable, add a small standalone UI.
- Keep visible progress, elapsed time and abort behavior; do not leave the UI dead during multi-block work.
- Keep configuration/path settings separate from engine internals.

## Current status / immediate next action

- Repository: `ziyaad30/hyperflow_h3_flash_low_vram`, default branch `main`.
- Initial docs and `debug/00_environment_check.py` have been pushed.
- The selected FL2VA Q4_K_M GGUF is stored at the canonical local path recorded above.
- Environment diagnostic has passed; Stage 0 is complete.
- Stage 1 is waiting for the GGUF download to finish, then the inspector can be run from the user's IDE or repository workflow without supplying a path argument.


## Stage 0 result — local environment diagnostic

- User ran `debug/00_environment_check.py` successfully on Windows 11.
- Confirmed Python 3.12.12, PyTorch 2.9.0+cu126, Triton 3.2.0, safetensors 0.8.0, gguf installed, psutil 7.2.1.
- CUDA 12.6 is available on NVIDIA GeForce GTX 1650, compute capability 7.5, 4.0 GiB VRAM; driver reported 610.88.
- Stage 0 environment check is complete. The FL2VA GGUF download is still in progress; no checkpoint inspection has been run yet.

## Stage 1 diagnostic added

- `debug/01_gguf_inspect.py` is a read-only GGUF inventory script. It reports selected metadata, tensor count, quantization-type counts, detected layer indices, factorised tensor names, endpoint tensor names and a focused tensor sample.
- It uses the `gguf` reader in read-only mode and does not move weights to CUDA or write diagnostic files.
- The inspector defaults to the canonical local checkpoint path recorded in **Local model paths**; no path argument should be needed.
- `--all-tensors` is available for a complete tensor manifest; use only if needed because output will be large.


## Diagnostic output and execution rules (mandatory)

- Never ask the user to run or type command-line commands. Do not provide terminal commands as the next step; use the repository/IDE workflow and make scripts self-running with saved configuration.
- Diagnostic scripts must print only compact, paste-friendly output. Default output must be a single-line JSON object, with concise summaries and strictly bounded samples (normally no more than 10–12 records). Never pretty-print large JSON, full tensor manifests, long tracebacks, or verbose logs by default.
- Do not add an option that encourages huge output (such as an all-tensors dump) to routine diagnostics. If deeper inspection is needed, summarize it in bounded chunks or write a user-requested report file rather than flooding stdout.
- Keep errors concise: status, stage, exception type, and a short message only. Never dump full tracebacks unless specifically requested.
- These rules apply to every diagnostic and test script in this project, not only the GGUF inspector.

# ASSISTANT WORKFLOW RULES — MANDATORY, ALWAYS APPLY

These rules are instructions to the assistant working on this repository. They are not optional and must be followed throughout every stage.

1. **AUTOMATICALLY PROCEED THROUGH TESTS:** When a test finishes and its result is available, analyse it, update project notes/status, and immediately prepare and push the next logical test or implementation step. The user must NOT have to say 'next', 'proceed', or ask for the next test each time. Continue stage by stage without waiting for permission between routine tests.
2. **NO COMMAND-LINE INSTRUCTIONS:** Never tell the user to run, type, or paste terminal/PowerShell/CMD commands. Make test scripts self-running with saved paths/settings and use the established repository/IDE workflow.
3. **COMPACT OUTPUT ONLY:** Every diagnostic/test must produce short, paste-friendly output by default: ideally one-line JSON, bounded samples, concise error summaries. Never flood the chat with long text, full tensor manifests, huge tracebacks, or verbose logs.
4. **PUSH THE WORK:** Make repository changes and push/commit them promptly. Do not ask for confirmation before routine next tests or fixes.
5. **NO FALSE TEST CLAIMS:** Never claim a test passed until the user has supplied its actual result. Clearly distinguish implemented, pushed, awaiting user execution, and passed.
6. **FOLLOW THE STAGED PLAN:** Do not skip diagnostic stages or jump into a full engine before validating checkpoint layout, tensor mapping, quantization, and numerical correctness.
7. **PRESERVE PROJECT CONSTRAINTS:** Keep this standalone (no ComfyUI/Diffusers/HyperFlow runtime dependencies), prefer Triton, avoid .pt and intermediate latent debug writes, do not hard-code/cap inference steps (reject zero only), and retain concise progress/abort requirements for the eventual UI.
8. **KEEP DOCUMENTATION CURRENT:** Update NOTES.md and BETA.md as appropriate when findings, stage status, constraints, or next steps change. Do not overwrite existing project notes; append or carefully integrate updates.
9. **USER OUTPUT LIMIT:** Assume the user cannot paste large outputs into chat. Design all tests around compact summaries and ask for only the smallest necessary output.
10. **AUTOMATIC NEXT ACTION:** At the end of each completed test stage, state the next stage and push its test/script without waiting for another user prompt. Only stop when an essential user-side action or missing input genuinely blocks progress.
## Stage 1 — actual GGUF inventory result (2026-12-13)

- [x] GGUF opened successfully in read-only mode: 8.43 GiB, 647 tensors.
- [x] Tensor types: BF16 296, F32 19, Q4_K 247, Q6_K 85.
- [x] 47 transformer blocks detected, indices 0–46.
- [x] Confirmed QKV [5376, 21504], MLP FC1 [5376, 28672], MLP FC2 [14336, 5376].
- [x] AdaLN projection tensors include [16, 96768] weights and [96768] bias.
- [x] Factorised MLP tensors are present; observed examples include FC1 down [5376,1792], up [1792,28672], and FC2 down [14336,2560], up [2560,5376].
- [ ] Inspector metadata result was empty; this is an inspector key-filter issue or an unexpected metadata layout, not proof that the GGUF has no metadata.
- [ ] No tensor payload values have been decoded or numerically validated yet.

## Stage 2 — GGUF layout diagnostic

- `debug/02_gguf_layout.py` is pushed. It uses the canonical GGUF path automatically and emits one compact JSON line.
- It inventories actual metadata key names, top-level tensor roots, block tensor families, quantization counts by block family, and a maximum of 10 factorised tensor examples.
- It performs no GPU loading and writes no diagnostic files.
- Next: analyse Stage 2 output, then build a bounded CPU reference test for the GGUF Q4_K/Q6_K block decoding actually present in this checkpoint.
## Stage 2 — GGUF layout results (2026-12-13)

- [x] Metadata is present: exactly three keys (`GGUF.version`, `GGUF.tensor_count`, `GGUF.kv_count`). The previous empty result was due to the earlier inspector's metadata handling.
- [x] 47 blocks, indices 0–46.
- [x] Block family counts: attention 3 tensors/block, MLP 2, AdaLN 1, norm1 1, norm2 1.
- [x] Attention quant counts: Q4_K 182, Q6_K 14, BF16 94.
- [x] MLP quant counts: Q6_K 69, Q4_K 59.
- [x] AdaLN BF16 94; norm1 BF16 47; norm2 BF16 47.
- [x] Factorised Q/K/V/output projections confirmed. Example stored shapes vary: Q/K down [5376,768], V down [5376,1024], output down [7168,1792]; corresponding up factors restore output dimensions. Do not assume a common rank.
- [x] Non-block modules include token_refiner, final_layer, endpoint_time_embedder, time_embedder, audio/video patch projections, condition_proj, rope and HyperFlow schedule/gate tensors.

## Stage 3 — quantized buffer/API probe

- `debug/03_quant_api_probe.py` pushed. It inspects the installed `gguf.quants` API and one raw packed Q4_K and Q6_K tensor buffer without decoding or moving weights to GPU.
- Output is one compact JSON line with API signatures and raw buffer dtype/shape/byte counts/offsets.
- Next after this probe: implement a CPU reference decode test using the installed GGUF quant implementation, then compare decoded values and matrix multiplication against an independent reference.
## Stage 3 — quant API and packed-buffer findings (2026-12-13)

- [x] Installed API exposes `gguf.quants.dequantize(data, qtype)`.
- [x] Selected Q4_K tensor `blocks.10.attn.k_proj.down.weight`: logical shape [5376,256], packed uint8 shape [256,3024], 774,144 bytes.
- [x] Selected Q6_K tensor `blocks.0.attn.out_proj.weight`: logical shape [7168,5376], packed uint8 shape [5376,5880], 31,610,880 bytes.
- [x] Packed byte counts agree with GGUF tensor byte counts for both samples.
- [x] Q4_K and Q6_K storage are exposed as uint8 packed rows. Do not assume `t.data.shape` equals logical tensor shape; quant blocks pack multiple values.
- [ ] Numeric decode correctness remains unverified until Stage 4 result is supplied.

## Stage 4 — CPU decode validation

- `debug/04_quant_cpu_decode.py` pushed. It decodes the same bounded Q4_K and Q6_K samples with the installed GGUF reference function on CPU.
- Checks decoded element count against logical tensor shape and verifies all values are finite; reports compact numeric statistics and elapsed decode time.
- This validates reference decoding and tensor sizing, not yet an independent custom decoder or GEMM implementation.
## Stage 4 — CPU quant decode results (2026-12-13)

- [x] Real Q4_K sample decoded successfully: logical GGUF shape [5376,256], NumPy decoded shape [256,5376], 1,376,256 finite float32 values; decode 0.017 s.
- [x] Real Q6_K sample decoded successfully: logical GGUF shape [7168,5376], NumPy decoded shape [5376,7168], 38,535,168 finite float32 values; decode 0.319 s.
- [x] Both decoded element counts exactly match their logical tensor element counts.
- [x] Q4_K stats: min -0.2650795, max 0.2611291, mean -3.5783e-5, std 0.0236623.
- [x] Q6_K stats: min -1.5878906, max 1.8391113, mean 1.6449e-5, std 0.0809214.
- [x] Important orientation finding: GGUF tensor shape is reversed relative to the 2D NumPy array returned by `dequantize`; the decoded arrays have conventional PyTorch linear weight shape [out_features,in_features] for these samples.
- [ ] This validates the installed reference decoder only; our own decoder and GPU kernels remain unimplemented/unvalidated.

## Stage 5 — reference linear/matmul orientation test

- `debug/05_quant_reference_matmul.py` pushed. It uses deterministic CPU inputs and compares NumPy matrix multiplication with `torch.nn.functional.linear` using each decoded real Q4_K/Q6_K tensor.
- Checks decoded weight orientation, output shapes and numerical agreement. It does not claim independent quant decoding; both paths intentionally consume the same trusted reference-decoded weights.
## Stage 5 — CPU reference linear/matmul results (2026-12-13)

- [x] NumPy `x @ W.T` and PyTorch `F.linear(x,W)` agree for both decoded real tensors using deterministic CPU inputs.
- [x] Q4_K: weight [256,5376], output [3,256], max absolute error 1.073e-6.
- [x] Q6_K: weight [5376,7168], output [3,5376], max absolute error 6.676e-6. The reported max relative error is larger near outputs close to zero; absolute error remains small and the allclose check passed.
- [x] Confirms decoded orientation and PyTorch linear semantics for these selected matrices. It does not test an independent quant decoder.

## Stage 6 — independent CPU Q4_K/Q6_K decoder

- `debug/06_custom_quant_decode.py` pushed. It implements Q4_K and Q6_K block unpacking in NumPy and compares the resulting full selected matrices elementwise with the installed GGUF reference decoder.
- Checks elementwise tolerance, RMSE, maximum absolute error, finite values and decode time. CPU only; no writes.
- Decoder layout follows the GGML Q4_K/Q6_K block layouts; this remains experimental until the user's result confirms parity.
## Stage 6 — independent decoder first result (2026-12-13)

- [x] Custom Q4_K decoder exactly matches the GGUF reference on the selected real tensor: max absolute error 0, RMSE 0.
- [ ] Initial Q6_K comparison failed: max absolute error 2.23695, RMSE 0.08294.
- [x] Root cause identified from the GGML Q6_K reference layout: the scale index advances by 8 for the second 128-value half of each 256-value block. The initial NumPy decoder reused the first half's scale indices.
- [x] Corrected `debug/06_custom_quant_decode.py` to apply `scale_base = n // 16` to all four scale lookups. Fix pushed; Q6_K parity is awaiting rerun.
- [ ] Do not proceed to GPU kernels until the corrected Q6_K decoder passes.

## Stage 6 — independent decoder final result (2026-12-13)

- [x] Q4_K custom decoder matches the installed GGUF reference exactly on the selected real tensor: 1,376,256 elements; max absolute error 0; RMSE 0.
- [x] Q6_K custom decoder matches the installed GGUF reference exactly on the selected real tensor: 38,535,168 elements; max absolute error 0; RMSE 0.
- [x] Stage 6 passes. Both independent CPU decoders are elementwise exact for their tested real checkpoint tensors.

## Stage 7 — bounded CUDA linear smoke

- [x] debug/07_cuda_linear_smoke.py pushed. It samples 32 rows × 4 quant blocks (1,024 input features) from each real Q4_K/Q6_K tensor, dequantizes only those packed slices with the GGUF reference, and compares CPU F.linear with CUDA F.linear.
- [x] The test reports device, peak allocated VRAM, transfer/compute times, shapes and max absolute error. It uses no full-tensor GPU allocation and performs no disk writes.
- [ ] Stage 7 is awaiting the user's execution result. This is a CUDA execution baseline, not yet a custom Triton quantized kernel.
- [ ] Next: after Stage 7 passes, implement and validate a small Triton quantized decode/GEMM kernel against this trusted baseline before scaling up.


## Reusable reference project — Krea 2

- Canonical reference repository: https://github.com/ziyaad30/Krea-2-LowVRAM
- It is acceptable and encouraged to refer back to this exact repository from time to time when a proven implementation pattern, memory-saving technique, loading strategy, or optimization is relevant.
- Krea 2 is a practical reference because its working approach has been effective for memory saving. Reuse lessons selectively, not blindly: inspect the relevant implementation and adapt it to H3's architecture, GGUF quantization, FL2VA sequence layout, and SM75 hardware.
- Keep this H3 project standalone. Referencing Krea 2 does not mean importing its runtime or coupling the repositories.

## Stage 6/7 completion and Stage 8 handoff (2026-12-13)

- [x] Stage 6 independent CPU Q4_K and Q6_K decoders both match the GGUF reference exactly on the selected real tensors (max absolute error 0; RMSE 0).
- [x] Stage 7 bounded CUDA F.linear smoke passed on NVIDIA GTX 1650. Q4_K max CPU/CUDA error 2.3842e-7; Q6_K 1.5497e-6; peak allocated VRAM 8.27 MiB. This only validates CUDA execution against CPU using reference-dequantized sample weights; it is not a custom quantized kernel.
- [x] Stage 8 Triton SM75 compile/launch passed: 4096 elements, max absolute error 0.0.
- [x] Stage 9 real-checkpoint Triton Q4_K decoder passed: 32 blocks / 8,192 values, max absolute error 0, RMSE 0; peak allocated VRAM 0.13 MiB.
- [x] Stage 10 real-checkpoint Triton Q6_K decoder passed exactly: 32 blocks / 8,192 values, max error 0, RMSE 0, peak allocated VRAM 0.13 MiB.


## Stage 8 completion (2026-12-13)

- [x] Triton 3.2.0 compiles and launches successfully on NVIDIA GTX 1650, compute capability 7.5 (SM75).
- Numerical probe: 4096 elements; max absolute error 0.0.
- Next: implement a small real-checkpoint Triton quantized decode/linear primitive and compare against the now-exact CPU decoder/reference path. Do not jump to full-tensor or full-model GPU loading.


## Stage 9 handoff (2026-12-13)

- Added `debug/09_triton_q4k_decode.py`: decodes 32 real Q4_K blocks (8,192 weights) directly in a Triton kernel on SM75 and compares every output against the installed GGUF reference decoder.
- The test is deliberately bounded; it does not load a full tensor/model into VRAM. It reports max error, RMSE, kernel time and peak allocated VRAM in compact JSON.
- Stage 9 is awaiting user execution. Do not claim the custom Q4_K Triton decoder is validated until the supplied result passes. Q6_K Triton decode follows after Q4_K parity is established.


## Stage 9 result and Stage 10 handoff (2026-12-13)

- [x] Triton Q4_K block decoder exactly matches the installed GGUF reference on 32 real blocks (8,192 values); max absolute error 0 and RMSE 0. Peak allocated VRAM was 0.13 MiB.
- Added `debug/10_triton_q6k_decode.py`: decodes 32 real Q6_K blocks (8,192 values) in Triton and compares element-for-element against `gguf.quants.dequantize`.
- [ ] Stage 10 is awaiting the user's result. Only after Q6_K parity passes should work proceed to fused Q4_K/Q6_K quantized GEMM.


## Stage 10 result and Stage 11 handoff (2026-12-13)

- [x] Triton Q6_K decoder exactly matches the installed GGUF reference on 32 real blocks (8,192 values): max absolute error 0, RMSE 0, peak allocated VRAM 0.13 MiB. Kernel time: 0.25024 s.
- [x] Together with Stage 9, both real-checkpoint Q4_K and Q6_K Triton block decoders now have exact parity on SM75.
- [ ] Stage 11: implement a bounded fused Q4_K quantized GEMM prototype, compare against dequantize-then-PyTorch linear, then extend to Q6_K only after Q4_K correctness is established.
- Decoder parity does not yet validate GEMM, transformer execution, or end-to-end generation.

## Licensing requirement — mandatory before release/distribution

- The code license used by the reference repository `https://github.com/Video-Rebirth/hyperflow-h3-flash` is **Apache License 2.0**. When this project is ready for its first distributable/release-ready implementation, add the Apache-2.0 `LICENSE` to this repository and apply the corresponding file-level notices to original project code.
- Do not add or claim the license has been applied prematurely. The user explicitly requested that we use the reference project's license when the project is ready.
- Review and preserve applicable attribution from the reference project's `THIRD_PARTY_NOTICES.md` whenever code is derived or adapted. In particular, the reference identifies portions derived from Hugging Face Diffusers and includes their copyright/license notices. Keep a project `THIRD_PARTY_NOTICES.md` if any such derived portions are used; do not copy unrelated notices.
- Apache-2.0 applies to the reference repository's code, **not automatically to model weights**. The reference project's notices state that MiniMax-H3 FL2VA/REF2VA weights and GGUF quantizations are distributed separately under the MiniMax H3 Community License Agreement. Treat model weights and checkpoints under their own applicable license; never describe them as Apache-2.0.
- Keep the standalone engine's own original implementation and any third-party-derived portions clearly distinguished. Before release, audit source provenance, copyright notices, dependencies, bundled assets, and model/adapter licenses.
- Reference license sources: https://github.com/Video-Rebirth/hyperflow-h3-flash/blob/main/LICENSE and https://github.com/Video-Rebirth/hyperflow-h3-flash/blob/main/THIRD_PARTY_NOTICES.md.


## Stage 11 handoff (2026-12-13)

- Added `debug/11_triton_q4k_fused_gemm.py` to fuse Q4_K block decoding directly into a small Triton matrix multiplication using 16 real output rows, 5,376 input features, and 4 input tokens.
- The result is compared against `gguf.quants.dequantize` followed by PyTorch `F.linear`; output tolerance is 2e-4. The test reports max error, RMSE, kernel time, and peak allocated VRAM.
- [ ] Stage 11 is pushed and awaiting the user's result. This is a correctness prototype, not yet a performance claim or production GEMM.


## Stage 11 compiler diagnostic follow-up (2026-12-13)

- First Stage 11 run reached Triton compilation but failed with `CompilationError`. The emitted message was truncated from the beginning of Triton's echoed source, so it did not include the actionable compiler diagnostic.
- Updated `debug/11_triton_q4k_fused_gemm.py` to emit the tail of the compiler exception (320 characters), preserving the actual diagnostic while keeping output compact.
- [ ] Stage 11 remains unresolved. Do not treat the fused GEMM as validated until the compiler issue is corrected and numerical parity passes.

- Follow-up diagnosis: Triton rejected the original 3D broadcast/reduction (`[4,1,256] * [1,16,256]`) with `Cannot make_shape_compatible` (dimension mismatch 16 vs 256). Reworked the kernel to process one output row per program, multiply a `[4,256]` token tile by one `[256]` decoded weight vector, and reduce across the feature axis. This is a compiler-shape workaround, not yet a correctness or speed pass; rerun Stage 11.


## Stage 11 result and Stage 12 handoff (2026-12-13)

- [x] Stage 11 fused Q4_K decode+GEMM passed on the GTX 1650 (SM75), using 4 tokens × 5,376 input features × 16 output rows from a real checkpoint tensor.
- Numerical parity against GGUF dequantization followed by PyTorch `F.linear`: max absolute error `3.5762787e-7`, RMSE `1.2724765e-7`; comfortably inside the test tolerance (`2e-4`).
- Measured kernel time `0.344327 s`; peak allocated VRAM `0.13 MiB`. This is a bounded correctness prototype; its timing includes first-call Triton compilation and is not a representative steady-state performance benchmark.
- The initial 3D broadcast kernel failed Triton shape compatibility. The per-output-row kernel compiled and passed exact-scale numerical comparison; retain this simpler SM75-compatible layout for now.
- Added `debug/12_triton_q6k_fused_gemm.py` to test the same fused decode+GEMM concept for Q6_K against the trusted GGUF/PyTorch reference. Stage 12 is awaiting the user's run; do not claim Q6_K fused GEMM passes yet.
- Decoder parity plus Stage 11 now establish a validated Q4_K fused path on a small real tensor slice. Full projection sizes, throughput, and memory behavior remain to be tested.


## Stage 12 result and Stage 13 handoff (2026-12-13)

- [x] Stage 12 fused Q6_K decode+GEMM passed on NVIDIA GTX 1650 (SM75), using 4 tokens × 7,168 input features × 16 output rows from a real checkpoint tensor.
- Numerical parity against GGUF dequantization followed by PyTorch `F.linear`: max absolute error `5.7220459e-6`, RMSE `1.8804268e-6`, within the `2e-4` tolerance.
- Measured kernel time `0.311581 s`; peak allocated VRAM `0.20 MiB`. This first-call measurement includes compilation and is not a steady-state performance benchmark.
- Together with Stage 11, both Q4_K and Q6_K fused decode+GEMM prototypes now pass bounded real-checkpoint parity on SM75. These tests validate only 16 output rows and 4 tokens, not full projection throughput or full-model behavior.
- Added `debug/13_expanded_fused_gemm.py`: tests 128 output rows for both quant formats, retains 4 input tokens, verifies against GGUF/PyTorch references, and reports median warmed kernel time over five launches plus peak allocated VRAM. Stage 13 is awaiting user execution.


## Stage 13 result and Stage 14 handoff (2026-12-13)

- [x] Stage 13 expanded both fused GEMM kernels to 128 output rows on GTX 1650 (SM75), with 4 input tokens and 5 warmed launches.
- Q4_K (`4 × 128 × 5,376`): max absolute error `1.1026859e-6`, RMSE `3.2420158e-7`, median warmed launch `0.000095 s`, peak allocated VRAM `0.45 MiB`.
- Q6_K (`4 × 128 × 7,168`): max absolute error `9.5367432e-6`, RMSE `2.1265080e-6`, median warmed launch `0.000130 s`, peak allocated VRAM `0.83 MiB`.
- Both passed the `2e-4` maximum-error threshold. These are warmed launch measurements for this small token batch and 128-row slice, not end-to-end model timings.
- Added `debug/14_fused_gemm_token_scaling.py`, expanding the activation batch to 64 tokens while retaining 128 output rows, to test whether the per-output-row/per-four-token launch strategy scales cleanly. Stage 14 is awaiting user execution.


## Stage 14 result and Stage 15 handoff (2026-12-13)

- [x] Stage 14 validated the 64-token activation batch for both fused kernels on GTX 1650 (SM75), retaining 128 output rows and five warmed launches.
- Q4_K (`64 × 128 × 5,376`): max absolute error `2.0265579e-6`, RMSE `3.3951036e-7`, median warmed launch `0.000938 s`, peak allocated VRAM `1.71 MiB`.
- Q6_K (`64 × 128 × 7,168`): max absolute error `1.0490417e-5`, RMSE `2.0587004e-6`, median warmed launch `0.001106 s`, peak allocated VRAM `2.50 MiB`.
- Both passed the `2e-4` maximum-error threshold. From 4 to 64 tokens, warmed launch time rose about 9.9× for Q4_K and 8.5× for Q6_K, while peak allocated VRAM remained below 3 MiB. These are bounded prototype timings, not full-model throughput.
- Added `debug/15_full_output_row_gemm.py`: 64 tokens, all 256 output rows for the selected Q4_K projection, and 512 output rows for the selected Q6_K projection. Stage 15 is awaiting user execution.


## Stage 15 result and Stage 16 handoff (2026-12-13)

- [x] Stage 15 passed on GTX 1650 (SM75) at 64 tokens for both tested projections.
- Q4_K selected projection, all 256 output rows (`64 × 256 × 5,376`): max absolute error `2.3841858e-6`, RMSE `4.9715385e-7`, median warmed launch `0.001791 s`, peak allocated VRAM `2.11 MiB`.
- Q6_K selected projection, 512 output rows (`64 × 512 × 7,168`): max absolute error `1.3351440e-5`, RMSE `2.2280540e-6`, median warmed launch `0.004313 s`, peak allocated VRAM `4.75 MiB`.
- Both passed the `2e-4` maximum-error threshold. This confirms full output-row coverage for the selected Q4_K factor projection and a larger Q6_K slice; it does not yet validate the complete 5,376-row Q6_K projection.
- Added `debug/16_full_q6k_projection_gemm.py` to test all 5,376 Q6_K output rows at 64 tokens against GGUF dequantization + PyTorch `F.linear`, with five warmed launches. Stage 16 is awaiting user execution.


## Stage 16 result and Stage 17 handoff (2026-12-13)

- [x] Stage 16 passed on GTX 1650 (SM75): complete Q6_K projection, 64 tokens × 5,376 output rows × 7,168 input features.
- Max absolute error `1.3351440e-5`, RMSE `2.0008069e-6`, median warmed kernel time `0.044447 s`, peak allocated VRAM `35.61 MiB`; passed the `2e-4` tolerance.
- This validates the entire selected real Q6_K projection with fused dequantization+GEMM and no separate GPU-resident dequantized weight matrix. Timing is the warmed kernel measurement, not end-to-end transformer performance.
- Added `debug/17_full_projection_token_scaling.py`: raises the activation batch to 256 tokens while testing the complete selected Q6_K projection (5,376 rows) and complete selected Q4_K factor projection (256 rows). Stage 17 is awaiting user execution.


## Stage 17 result and Stage 18 handoff (2026-12-13)

- [x] Stage 17 passed on GTX 1650 (SM75) at 256 tokens for both complete selected projections.
- Q4_K (`256 × 256 × 5,376`): max absolute error `2.6226044e-6`, RMSE `4.9149241e-7`, median warmed kernel `0.008228 s`, peak allocated VRAM `6.24 MiB`.
- Q6_K (`256 × 5,376 × 7,168`): max absolute error `1.5258789e-5`, RMSE `2.0003024e-6`, median warmed kernel `0.131567 s`, peak allocated VRAM `42.40 MiB`.
- Both passed the `2e-4` tolerance. Q6_K execution rose from 44.447 ms at 64 tokens to 131.567 ms at 256 tokens (about 2.96× for 4× tokens); this is a bounded projection benchmark, not full-model throughput.
- Added `debug/18_full_projection_512_token_scaling.py` to test both selected complete projections at 512 tokens. Stage 18 is awaiting user execution.


## Stage 18 result and Stage 19 handoff (2026-12-13)

- [x] Stage 18 passed on GTX 1650 (SM75) at 512 tokens for both complete selected projections.
- Q4_K (`512 × 256 × 5,376`): max absolute error `3.8146973e-6`, RMSE `5.0800281e-7`, median warmed kernel `0.016520 s`, peak allocated VRAM `11.74 MiB`.
- Q6_K (`512 × 5,376 × 7,168`): max absolute error `2.0980835e-5`, RMSE `2.1070791e-6`, median warmed kernel `0.262931 s`, peak allocated VRAM `54.65 MiB`.
- Both passed the `2e-4` tolerance. Doubling from 256 to 512 tokens approximately doubled warmed execution time for both formats, with peak allocated VRAM remaining modest for these isolated projections. These are kernel benchmarks, not end-to-end model throughput.
- Added `debug/19_full_projection_1024_token_scaling.py` to extend the same full-projection parity and resource test to 1,024 tokens. Stage 19 is awaiting user execution.


## Stage 19 result and Stage 20 handoff (2026-12-13)

- [x] Stage 19 passed on GTX 1650 (SM75) at 1,024 tokens for both complete selected projections.
- Q4_K (`1,024 × 256 × 5,376`): max absolute error `3.8146973e-6`, RMSE `5.0736372e-7`, median warmed kernel `0.032927 s`, peak allocated VRAM `23.74 MiB`.
- Q6_K (`1,024 × 5,376 × 7,168`): max absolute error `2.2888184e-5`, RMSE `2.1059818e-6`, median warmed kernel `0.530874 s`, peak allocated VRAM `80.15 MiB`.
- Both passed the `2e-4` tolerance. Doubling from 512 to 1,024 tokens approximately doubled warmed execution time; the complete selected Q6_K projection used 80.15 MiB peak allocated VRAM. These are isolated kernel benchmarks, not end-to-end model throughput.
- Added `debug/20_full_q6k_qkv_projection.py` to validate a different full Q6_K projection (`blocks.0.attn.qkv_proj.weight`, logical shape `[5376, 21504]`) at 16 tokens. This expands input-width coverage from 7,168 to 21,504 features. Stage 20 is awaiting user execution.


## Stage 20 result and Stage 21 handoff (2026-12-13)

- [x] Stage 20 passed on GTX 1650 (SM75): complete Q6_K QKV projection `blocks.0.attn.qkv_proj.weight`, logical shape `[5,376, 21,504]`, at 16 tokens.
- Max absolute error `3.0517578e-5`, RMSE `4.0370110e-6`, median warmed kernel `0.033284 s`, peak allocated VRAM `92.33 MiB`; passed the `2e-4` tolerance.
- This extends full-projection coverage to a 21,504-feature input width. It remains a projection-level benchmark, not end-to-end model throughput.
- Added `debug/21_full_q6k_mlp_fc1_projection.py` to test a different model family: the complete Q6_K MLP `fc1` projection (`blocks.0.mlp.fc1.weight`, expected logical shape `[5,376, 28,672]`) at 4 tokens. The script checks tensor shape and quantization before launching. Stage 21 is awaiting user execution.


## Stage 21 result and Stage 22 handoff (2026-12-13)

- [x] Stage 21 passed on GTX 1650 (SM75): complete Q6_K MLP `fc1` projection `blocks.0.mlp.fc1.weight`, logical shape `[5,376, 28,672]`, at 4 tokens.
- Max absolute error `6.1035156e-5`, RMSE `8.6657592e-6`, median warmed kernel `0.011183 s`, peak allocated VRAM `121.11 MiB`; passed the `2e-4` tolerance.
- This validates the fused Q6_K kernel on the MLP expansion projection with 28,672 input features. Peak allocation is higher than the attention projections but remains bounded for this isolated test.
- Added `debug/22_full_mlp_fc2_projection.py` to validate the full MLP `fc2` projection (`blocks.0.mlp.fc2.weight`, expected logical shape `[14,336, 5,376]`) at 4 tokens. It detects the tensor's actual Q4_K/Q6_K type and dispatches the matching fused kernel, checking shape and type before execution. Stage 22 is awaiting user execution.


## Stage 22 result and Stage 23 handoff (2026-12-13)

- [x] Stage 22 passed on GTX 1650 (SM75): complete Q6_K MLP `fc2` projection `blocks.0.mlp.fc2.weight`, logical shape `[14,336, 5,376]`, at 4 tokens.
- Max absolute error `1.9073486e-5`, RMSE `3.0819397e-6`, median warmed kernel `0.005636 s`, peak allocated VRAM `60.59 MiB`; passed the `2e-4` tolerance.
- Both complete MLP projections (`fc1` and `fc2`) now pass at 4 tokens. Stage 22 confirms the Q6_K fused kernel on the MLP contraction projection as well as the expansion projection.
- Added `debug/23_full_q6k_mlp_fc1_16_tokens.py` to repeat the complete Q6_K `fc1` projection at 16 tokens. This checks token scaling while keeping all 5,376 output rows and 28,672 input features. Stage 23 is awaiting user execution.


## Stage 23 result and Stage 24 handoff (2026-12-13)

- [x] Stage 23 passed on GTX 1650 (SM75): complete Q6_K MLP `fc1` projection `blocks.0.mlp.fc1.weight`, logical shape `[5,376, 28,672]`, at 16 tokens.
- Max absolute error `5.3405762e-5`, RMSE `7.6643564e-6`, median warmed kernel `0.044324 s`, peak allocated VRAM `122.66 MiB`; passed the `2e-4` tolerance.
- Compared with Stage 21 at 4 tokens (11.183 ms, 121.11 MiB), 16 tokens took 44.324 ms (approximately 3.96× the runtime) with nearly unchanged peak allocation. Accuracy remains within tolerance.
- Added `debug/24_full_mlp_fc2_16_tokens.py` to validate the full Q6_K MLP `fc2` projection `[14,336, 5,376]` at 16 tokens. Stage 24 is awaiting user execution.


## Stage 24 result and Stage 25 handoff (2026-12-13)

- [x] Stage 24 passed on GTX 1650 (SM75): complete Q6_K MLP `fc2` projection `blocks.0.mlp.fc2.weight`, logical shape `[14,336, 5,376]`, at 16 tokens.
- Max absolute error `2.2888184e-5`, RMSE `3.0713009e-6`, median warmed kernel `0.022286 s`, peak allocated VRAM `61.50 MiB`; passed the `2e-4` tolerance.
- Compared with Stage 22 at 4 tokens (5.636 ms, 60.59 MiB), 16 tokens took 22.286 ms (approximately 3.95× runtime) with nearly unchanged peak allocation. Both MLP projections now show close-to-linear runtime scaling from 4 to 16 tokens and stable isolated-kernel memory.
- Added `debug/25_full_q6k_mlp_fc1_64_tokens.py` to test the full Q6_K MLP `fc1` projection at 64 tokens, extending the scaling check beyond 16 tokens. Stage 25 is awaiting user execution.


## Stage 25 result and Stage 26 handoff (2026-12-13)

- [x] Stage 25 passed on GTX 1650 (SM75): complete Q6_K MLP `fc1` projection `blocks.0.mlp.fc1.weight`, logical shape [5,376, 28,672], at 64 tokens.
- Max absolute error `6.1035156e-5`, RMSE `7.6528531e-6`, median warmed kernel time `0.131032 s`, peak allocated VRAM `129.00 MiB`; passed the `2e-4` tolerance.
- Compared with 16 tokens (44.324 ms, 122.66 MiB), 64 tokens took 131.032 ms (approximately 2.96× runtime for 4× tokens), with peak allocation increasing only 6.34 MiB. Accuracy remains stable.
- Added `debug/26_full_mlp_fc2_64_tokens.py` to validate the complete `fc2` projection [14,336, 5,376] at the same 64-token workload. Stage 26 is awaiting user execution.


## Stage 26 result and Stage 27 handoff (2026-12-13)

- [x] Stage 26 passed on GTX 1650 (SM75): complete Q6_K MLP `fc2` projection `blocks.0.mlp.fc2.weight`, logical shape [14,336, 5,376], at 64 tokens.
- Max absolute error `2.2888184e-5`, RMSE `3.0641681e-6`, median warmed kernel time `0.066969 s`, peak allocated VRAM `65.50 MiB`; passed the `2e-4` tolerance.
- Compared with 16 tokens (22.286 ms, 61.50 MiB), 64 tokens took 66.969 ms (approximately 3.00× runtime for 4× tokens), with peak allocation increasing only 4.00 MiB. Both full MLP projections now pass at 4, 16 and 64 tokens.
- Added `debug/27_full_q6k_mlp_fc1_256_tokens.py` to extend the full `fc1` projection to 256 tokens. Stage 27 is awaiting user execution.


## Stage 27 result and Stage 28 handoff (2026-12-13)

- [x] Stage 27 passed on GTX 1650 (SM75): complete Q6_K MLP `fc1` projection `blocks.0.mlp.fc1.weight`, logical shape [5,376, 28,672], at 256 tokens.
- Max absolute error `6.1035156e-5`, RMSE `7.6443785e-6`, median warmed kernel time `0.528341 s`, peak allocated VRAM `153.84 MiB`; passed the `2e-4` tolerance.
- Compared with 64 tokens (131.032 ms, 129.00 MiB), 256 tokens took 528.341 ms (approximately 4.03× runtime for 4× tokens), with peak allocation increasing 24.84 MiB. Accuracy remained stable.
- Added `debug/28_full_mlp_fc2_256_tokens.py` to test the complete `fc2` projection [14,336, 5,376] at 256 tokens. Stage 28 is awaiting user execution.


## Stage 28 result and Stage 29 handoff (2026-12-13)

- [x] Stage 28 passed on GTX 1650 (SM75): complete Q6_K MLP `fc2` projection `blocks.0.mlp.fc2.weight`, logical shape [14,336, 5,376], at 256 tokens.
- Max absolute error `2.2888184e-5`, RMSE `3.0639480e-6`, median warmed kernel time `0.262418 s`, peak allocated VRAM `80.29 MiB`; passed the `2e-4` tolerance.
- Compared with Stage 26 at 64 tokens (66.969 ms, 65.50 MiB), runtime scaled approximately 3.92× for 4× tokens; peak allocation increased 14.79 MiB. Accuracy remained stable.
- Added `debug/29_full_q6k_mlp_fc1_512_tokens.py` to test complete Q6_K MLP `fc1` [5,376, 28,672] at 512 tokens. Stage 29 is awaiting user execution.


## Stage 29 result and Stage 30 handoff (2026-12-13)

- [x] Stage 29 passed on GTX 1650 (SM75): complete Q6_K MLP `fc1` projection `blocks.0.mlp.fc1.weight`, logical shape [5,376, 28,672], at 512 tokens.
- Max absolute error `9.9182129e-5`, RMSE `8.7004555e-6`, median warmed kernel time `1.058196 s`, peak allocated VRAM `187.09 MiB`; passed the `2e-4` tolerance.
- Compared with Stage 27 at 256 tokens (528.341 ms, 153.84 MiB), doubling tokens produced approximately 2.00× runtime and +33.25 MiB peak allocation. Accuracy remains within tolerance.
- Added `debug/30_full_mlp_fc2_512_tokens.py` to test complete Q6_K MLP `fc2` [14,336, 5,376] at 512 tokens. Stage 30 is awaiting user execution.


## Stage 30 result and Stage 31 handoff (2026-12-13)

- [x] Stage 30 passed on GTX 1650 (SM75): complete Q6_K MLP `fc2` projection `blocks.0.mlp.fc2.weight`, logical shape [14,336, 5,376], at 512 tokens.
- Max absolute error `2.2888184e-5`, RMSE `3.0655622e-6`, median warmed kernel time `0.527517 s`, peak allocated VRAM `98.79 MiB`; passed the `2e-4` tolerance.
- Compared with Stage 28 at 256 tokens (262.418 ms, 80.29 MiB), doubling tokens produced approximately 2.01× runtime and +18.50 MiB peak allocation. Accuracy remains stable.
- Added `debug/31_full_q6k_mlp_fc1_1024_tokens.py` to test complete Q6_K MLP `fc1` [5,376, 28,672] at 1,024 tokens. Stage 31 is awaiting user execution.


## Stage 31 result and Stage 32 handoff (2026-12-13)

- [x] Stage 31 passed on GTX 1650 (SM75): complete Q6_K MLP `fc1` projection `blocks.0.mlp.fc1.weight`, logical shape [5,376, 28,672], at 1,024 tokens.
- Max absolute error `9.9182129e-5`, RMSE `8.6953014e-6`, median warmed kernel time `2.121456 s`, peak allocated VRAM `254.59 MiB`; passed the `2e-4` tolerance.
- Compared with Stage 29 at 512 tokens (1.058196 s, 187.09 MiB), doubling tokens produced approximately 2.01× runtime and +67.50 MiB peak allocation. Accuracy remains within tolerance.
- Added `debug/32_full_mlp_fc2_1024_tokens.py` to test complete Q6_K MLP `fc2` [14,336, 5,376] at 1,024 tokens. Stage 32 is awaiting user execution.


## Stage 32 result and Stage 33 handoff (2026-12-13)

- [x] Stage 32 passed on GTX 1650 (SM75): complete Q6_K MLP `fc2` projection `blocks.0.mlp.fc2.weight`, logical shape [14,336, 5,376], at 1,024 tokens.
- Max absolute error `2.6702881e-5`, RMSE `3.0658446e-6`, median warmed kernel time `1.059778 s`, peak allocated VRAM `138.29 MiB`; passed the `2e-4` tolerance.
- Compared with Stage 30 at 512 tokens (527.517 ms, 98.79 MiB), doubling tokens produced approximately 2.01× runtime and +39.50 MiB peak allocation. Accuracy remains stable.
- Added `debug/33_full_q6k_mlp_fc1_2048_tokens.py` to test complete Q6_K MLP `fc1` [5,376, 28,672] at 2,048 tokens. Stage 33 is awaiting user execution.


## Stage 33 result and Stage 34 handoff (2026-12-13)

- [x] Stage 33 passed on GTX 1650 (SM75): complete Q6_K MLP `fc1` projection `blocks.0.mlp.fc1.weight`, logical shape [5,376, 28,672], at 2,048 tokens.
- Max absolute error `1.0681152e-4`, RMSE `8.6955306e-6`, median warmed kernel time `4.253828 s`, peak allocated VRAM `386.59 MiB`; passed the `2e-4` tolerance.
- Compared with Stage 31 at 1,024 tokens (2.121456 s, 254.59 MiB), doubling tokens produced approximately 2.00× runtime and +132.00 MiB peak allocation. Maximum error remains within tolerance; RMSE is effectively unchanged.
- Added `debug/34_full_mlp_fc2_2048_tokens.py` to test complete Q6_K MLP `fc2` [14,336, 5,376] at 2,048 tokens. Stage 34 is awaiting user execution.


## Stage 34 result and Stage 35 handoff (2026-12-13)

- [x] Stage 34 passed on GTX 1650 (SM75): complete Q6_K MLP `fc2` projection `blocks.0.mlp.fc2.weight`, logical shape [14,336, 5,376], at 2,048 tokens.
- Max absolute error `2.6702881e-5`, RMSE `3.0653832e-6`, median warmed kernel time `2.131064 s`, peak allocated VRAM `214.29 MiB`; passed the `2e-4` tolerance.
- Compared with Stage 32 at 1,024 tokens (1.059778 s, 138.29 MiB), doubling tokens produced approximately 2.01× runtime and +76.00 MiB peak allocation. Accuracy remains stable.
- Added `debug/35_full_q6k_mlp_fc1_4096_tokens.py` to extend complete Q6_K MLP `fc1` [5,376, 28,672] to 4,096 tokens. Stage 35 is awaiting user execution.


## Stage 35 result and Stage 36 handoff (2026-12-13)

- [x] Stage 35 passed on GTX 1650 (SM75): complete Q6_K MLP `fc1` projection `blocks.0.mlp.fc1.weight`, logical shape [5,376, 28,672], at 4,096 tokens.
- Max absolute error `1.0681152e-4`, RMSE `8.6972805e-6`, median warmed kernel time `8.575375 s`, peak allocated VRAM `652.59 MiB`; passed the `2e-4` tolerance.
- Compared with Stage 33 at 2,048 tokens (4.253828 s, 386.59 MiB), doubling tokens produced approximately 2.02× runtime and +266.00 MiB peak allocation. RMSE remains stable.
- Added `debug/36_full_mlp_fc2_4096_tokens.py` to test complete Q6_K MLP `fc2` [14,336, 5,376] at 4,096 tokens. Stage 36 is pushed and awaiting user execution.


## Stage 36 result and Stage 37 handoff (2026-12-13)

- [x] Stage 36 passed on GTX 1650 (SM75): complete Q6_K MLP `fc2` projection `blocks.0.mlp.fc2.weight`, logical shape [14,336, 5,376], at 4,096 tokens.
- Max absolute error `2.6702881e-5`, RMSE `3.0649865e-6`, median warmed kernel time `4.278631 s`, peak allocated VRAM `368.29 MiB`; passed the `2e-4` tolerance.
- Compared with Stage 34 at 2,048 tokens (2.131064 s, 214.29 MiB), doubling tokens produced approximately 2.01× runtime and +154.00 MiB peak allocation. Accuracy remains stable.
- Added `debug/37_full_q6k_mlp_fc1_8192_tokens.py` to extend the complete Q6_K MLP `fc1` [5,376, 28,672] projection to 8,192 tokens. Stage 37 is pushed and awaiting user execution.


## Stage 37 — full Q6_K MLP fc1 at 8,192 tokens: PASS

- Complete `blocks.0.mlp.fc1.weight` [5,376, 28,672] passed on GTX 1650 (SM75).
- Max absolute error 1.0681152e-4; RMSE 8.6972477e-6; median warmed kernel 17.266035 s; peak allocated VRAM 1,184.59 MiB.
- Compared with 4,096 tokens, runtime scaled 2.00× and peak allocation increased 532.00 MiB. Passed the 2e-4 tolerance.

## Stage 38 — full Q6_K MLP fc2 at 8,192 tokens: AWAITING TEST

- Pushed `debug/38_full_mlp_fc2_8192_tokens.py`.
- Tests the complete `blocks.0.mlp.fc2.weight` [14,336, 5,376] projection at 8,192 tokens against GGUF reference dequantization + PyTorch F.linear.
- Five warmed repeats; tolerance 2e-4; compact one-line JSON output.


## Stage 38 — full Q6_K MLP fc2 at 8,192 tokens: PASS

- Complete `blocks.0.mlp.fc2.weight` [14,336, 5,376] passed on GTX 1650 (SM75).
- Max absolute error 3.0517578e-5; RMSE 3.0643282e-6; median warmed kernel 8.626630 s; peak allocated VRAM 676.29 MiB.
- Compared with 4,096 tokens, runtime scaled 2.02× and peak allocation increased 308.00 MiB. Passed the 2e-4 tolerance.

## Stage 39 — full Q6_K MLP fc1 at 16,384 tokens: AWAITING TEST

- Pushed `debug/39_full_q6k_mlp_fc1_16384_tokens.py`.
- Extends complete `blocks.0.mlp.fc1.weight` [5,376, 28,672] to 16,384 tokens.
- Five warmed repeats; tolerance 2e-4; compact one-line JSON output.


## Stage 39 — full Q6_K MLP fc1 at 16,384 tokens: PASS

- Complete Q6_K `blocks.0.mlp.fc1.weight` [5,376, 28,672] passed on GTX 1650 (SM75).
- Max absolute error 1.2207031e-4; RMSE 8.6954469e-6; median warmed kernel 34.947441 s; peak allocated VRAM 2,248.59 MiB.
- Compared with Stage 37 at 8,192 tokens, runtime scaled 2.02× and peak allocation increased 1,064.00 MiB. The result remains within the 2e-4 tolerance and demonstrates that this complete projection fits at 16,384 tokens on the target GPU.
- Stage 40: `debug/40_full_mlp_fc2_16384_tokens.py` tests the complete Q6_K MLP fc2 [14,336, 5,376] at 16,384 tokens with five warmed repeats and the same 2e-4 parity threshold.


## Stage 40 — full Q6_K MLP fc2 at 16,384 tokens: PASS

- Complete `blocks.0.mlp.fc2.weight` [14,336, 5,376] passed on GTX 1650 (SM75).
- Max absolute error 3.0517578e-5; RMSE 3.0644717e-6; median warmed kernel 17.412023 s; peak allocated VRAM 1,292.29 MiB.
- Compared with Stage 38 at 8,192 tokens, runtime scaled 2.02× and peak allocation increased 616.00 MiB. This completes full MLP `fc1` and `fc2` parity at 16,384 tokens.
- Stage 41 extends the complete Q6_K attention QKV projection [5,376, 21,504] from 16 to 16,384 tokens to validate the next major transformer projection at the same sequence scale.


## Stage 41 — full Q6_K attention QKV at 16,384 tokens: PASS

- Complete Q6_K `blocks.0.attn.qkv_proj.weight` [5,376, 21,504] passed on GTX 1650 (SM75) at 16,384 tokens.
- Max absolute error `8.39233398e-5`; RMSE `4.48572746e-6`; median warmed kernel `26.144504 s`; peak allocated VRAM `1,770.44 MiB`.
- Passed the `2e-4` parity tolerance. Together with Stages 39 and 40, the complete QKV, MLP fc1 and MLP fc2 projections have now all passed at 16,384 tokens.

## Stage 42 — full Q4_K factorised K-projection down matrix at 16,384 tokens: AWAITING TEST

- Added `debug/42_full_q4k_k_down_16384_tokens.py` to validate `blocks.10.attn.k_proj.down.weight`, logical shape [256, 5,376], at 16,384 tokens.
- This extends the real-checkpoint Q4_K factorised projection test from Stage 17 to the same large token count used by the Q6_K tests.
- Five warmed repeats; GGUF reference dequantization + PyTorch `F.linear`; `2e-4` tolerance; compact one-line JSON output.


## Stage 42 — full Q4_K factorised K-projection down matrix at 16,384 tokens: PASS

- `blocks.10.attn.k_proj.down.weight` [256, 5,376] passed on GTX 1650 (SM75) at 16,384 tokens.
- Max absolute error `4.2915344e-6`; RMSE `5.0635435e-7`; median warmed kernel `0.524163 s`; peak allocated VRAM `352.74 MiB`.
- Passed the `2e-4` tolerance with substantial margin. This validates the complete Q4_K factorised K down projection at the same token scale as the Q6_K QKV and MLP tests.

## Stage 43 — full Q4_K factorised Q-projection down matrix at 16,384 tokens: PASS

- The corrected test used the actual logical weight shape `[512, 5,376]` and passed at 16,384 tokens on GTX 1650 (SM75): max absolute error `4.7683716e-6`, RMSE `3.7173902e-7`, median warmed kernel `1.049073 s`, peak allocated VRAM `369.48 MiB`.
- This validates the full Q4_K Q-down matrix against GGUF reference dequantization + PyTorch `F.linear` within the `2e-4` tolerance. The earlier `[256,10,752]` result remains invalid and is not counted.

## Stage 44 — inspect factorised attention tensor layouts: AWAITING TEST

- Added `debug/44_inspect_factorised_attention_layouts.py` to report the GGUF shapes, quant types, and packed byte counts for block 10 Q/K/V down and up projection tensors.
- This is a metadata-only inspection (no CUDA allocation or kernel launch). Its output will determine the next valid projection test rather than assuming Q/K/V share dimensions.


## Stage 44 — factorised attention tensor layout inspection: PASS

- User-supplied GGUF metadata confirms Q down `[5376,512]` (logical `[512,5376]`, 1,548,288 packed bytes), Q up `[512,7168]`; K down `[5376,256]` (logical `[256,5376]`, 774,144 bytes), K up `[256,7168]`; V down `[5376,512]` (logical `[512,5376]`, 1,548,288 bytes), V up `[512,7168]`. All six are quant type 12 (Q4_K); no expected tensors are missing.
- This establishes distinct Q/V rank 512 and K rank 256. The Q/V down matrices must not be tested using K's 256-row dimensions.

## Stage 45 — full Q4_K factorised V-projection down matrix at 16,384 tokens: AWAITING TEST

- Added `debug/45_full_q4k_v_down_16384_tokens.py` for `blocks.10.attn.v_proj.down.weight`, logical shape `[512, 5,376]`, confirmed by Stage 44 GGUF metadata.
- Five warmed repeats, full 512 output rows, GGUF reference dequantization + PyTorch `F.linear`, `2e-4` tolerance, compact one-line JSON.
- This checks V-down independently; Q/V rank 512 and K rank 256 must remain distinct in the loader and kernel metadata.

## Stage 45 — full Q4_K factorised V-projection down matrix at 16,384 tokens: PASS

- `blocks.10.attn.v_proj.down.weight`, logical shape `[512, 5,376]`, passed on GTX 1650 (SM75) at 16,384 tokens.
- Max absolute error `7.6293945e-6`; RMSE `6.8402011e-7`; median warmed kernel `1.048097 s`; peak allocated VRAM `369.48 MiB`.
- Passed the `2e-4` tolerance. Q, K and V factorised down projections now all have full-shape 16,384-token Triton parity tests: Q rank 512, K rank 256, V rank 512.

## Stage 46 — full Q4_K factorised Q-projection up matrix at 16,384 tokens: AWAITING TEST

- Next validate `blocks.10.attn.q_proj.up.weight`, logical shape `[7,168, 512]`, confirmed by Stage 44 GGUF metadata.
- Five warmed repeats, GGUF reference dequantization + PyTorch `F.linear`, `2e-4` tolerance, compact one-line JSON. This checks the up-projection separately from its down factor.


## Stage 46 — full Q4_K factorised Q-projection up matrix at 16,384 tokens: PASS

- `blocks.10.attn.q_proj.up.weight`, logical shape `[7,168, 512]`, passed on GTX 1650 (SM75) at 16,384 tokens.
- Max absolute error `1.2207031e-4`; RMSE `1.5639151e-6`; median warmed kernel `1.607578 s`; peak allocated VRAM `481.97 MiB`.
- Passed the `2e-4` tolerance. Q down and up factors are now independently validated at their actual logical dimensions.

## Stage 47 — full Q4_K factorised K-projection up matrix at 16,384 tokens: AWAITING TEST

- Next validate `blocks.10.attn.k_proj.up.weight`, logical shape `[7,168, 256]`, confirmed by Stage 44 GGUF metadata.
- Five warmed repeats, GGUF reference dequantization + PyTorch `F.linear`, `2e-4` tolerance, compact one-line JSON.


## Stage 47 — full Q4_K factorised K-projection up matrix at 16,384 tokens: PASS

- `blocks.10.attn.k_proj.up.weight`, logical shape `[7,168, 256]`, passed on GTX 1650 (SM75) at 16,384 tokens.
- Max absolute error `1.4495850e-4`; RMSE `1.8969407e-6`; median warmed kernel `0.844744 s`; peak allocated VRAM `464.98 MiB`.
- Passed the `2e-4` tolerance. K down and up factors are now independently validated at their actual logical dimensions.

## Stage 48 — full Q4_K factorised V-projection up matrix at 16,384 tokens: AWAITING TEST

- Next validate `blocks.10.attn.v_proj.up.weight`, logical shape `[7,168, 512]`, confirmed by Stage 44 GGUF metadata.
- Five warmed repeats, GGUF reference dequantization + PyTorch `F.linear`, `2e-4` tolerance, compact one-line JSON.


## Stage 48 — full Q4_K factorised V-projection up matrix at 16,384 tokens: PASS

- `blocks.10.attn.v_proj.up.weight`, logical shape `[7,168, 512]`, passed on GTX 1650 (SM75) at 16,384 tokens. The first attempt was invalid because its test script mistakenly used input rank 256; the corrected script uses rank 512 and validates the actual 2,064,384-byte payload.
- Corrected run: max absolute error `4.1961670e-5`; RMSE `1.1617161e-6`; median warmed kernel `1.607626 s`; peak allocated VRAM `481.97 MiB`.
- Passed the `2e-4` tolerance. All six Q/K/V factorised down/up matrices now have independent full-shape 16,384-token parity coverage using their correct GGUF dimensions.

## Stage 49 — fused factorised Q-projection down+up: AWAITING TEST DESIGN

- All six factor matrices have now passed individually. Next milestone is validate the actual factorised Q-projection composition (down then up), including the intermediate rank-512 activation, against a reference that applies the two GGUF matrices sequentially. This tests composition and intermediate precision, not just each GEMM in isolation.


## Stage 49 — sequential Q4_K factorised Q-projection down+up at 16,384 tokens: AWAITING TEST

- Validate the actual composition for `blocks.10.attn.q_proj.down.weight` `[512,5376]` followed by `blocks.10.attn.q_proj.up.weight` `[7168,512]`.
- Both Triton GEMMs execute sequentially with the intermediate rank-512 activation retained on GPU. Compare the final output against sequential PyTorch `F.linear` using independently GGUF-dequantized reference weights.
- Five warmed end-to-end repeats; report combined time, final-output max absolute error/RMSE and peak allocated VRAM. Acceptance tolerance: `2e-4` max absolute error.


## Stage 49 — sequential Q4_K factorised Q-projection down+up at 16,384 tokens: PASS

- Full composition `[16384,5376] → [16384,512] → [16384,7168]` passed on GTX 1650 (SM75), with the intermediate rank-512 activation retained on GPU.
- Compared final Triton output against sequential PyTorch `F.linear` using GGUF-dequantized down/up weights.
- Max absolute error `2.4795532e-5`; RMSE `1.2890121e-6`; median warmed end-to-end time `2.653491 s`; peak allocated VRAM `1603.45 MiB`.
- Passed the `2e-4` tolerance. This validates sequential composition in addition to the individual Q-down and Q-up GEMM tests.

## Stage 50 — sequential Q4_K factorised K-projection down+up at 16,384 tokens: AWAITING TEST

- Validate `blocks.10.attn.k_proj.down.weight` `[256,5376]` followed by `blocks.10.attn.k_proj.up.weight` `[7168,256]`.
- Keep the rank-256 intermediate on GPU; compare final output with sequential PyTorch `F.linear` using GGUF-dequantized weights. Five warmed end-to-end repeats; `2e-4` max-error tolerance.


## Stage 50 — sequential Q4_K factorised K-projection down+up at 16,384 tokens: PASS

- Full K composition `[16384,5376] → [16384,256] → [16384,7168]` passed on GTX 1650 (SM75), with the intermediate rank-256 activation retained on GPU.
- Compared final Triton output against sequential PyTorch `F.linear` using GGUF-dequantized down/up weights.
- Max absolute error `2.4795532e-5`; RMSE `1.4046205e-6`; median warmed end-to-end time `1.369237 s`; peak allocated VRAM `1585.72 MiB`.
- Passed the `2e-4` tolerance.

## Stage 51 — sequential Q4_K factorised V-projection down+up at 16,384 tokens: AWAITING TEST

- Validate `blocks.10.attn.v_proj.down.weight` `[512,5376]` followed by `blocks.10.attn.v_proj.up.weight` `[7168,512]`.
- Keep the rank-512 intermediate on GPU; compare final output with sequential PyTorch `F.linear` using GGUF-dequantized weights. Five warmed end-to-end repeats; `2e-4` max-error tolerance.


## Stage 51 — sequential Q4_K factorised V-projection down+up at 16,384 tokens: PASS

- Full V composition `[16384,5376] → [16384,512] → [16384,7168]` passed on GTX 1650 (SM75), retaining the rank-512 intermediate on GPU.
- Max absolute error `2.9563904e-5`; RMSE `1.7555146e-6`; median warmed end-to-end time `2.653519 s`; peak allocated VRAM `1603.45 MiB`.
- Passed the `2e-4` tolerance. All three factorised Q/K/V down+up compositions now pass individually.

## Stage 52 — complete factorised Q/K/V composition at 16,384 tokens: AWAITING TEST

- Added `debug/52_q4k_factorised_qkv_composition_16384_tokens.py`. Runs Q, K and V down+up paths sequentially from the same input, reuses a rank-512 scratch activation, and retains all three 7,168-wide outputs for a complete QKV result.
- Validates each projection against sequential PyTorch `F.linear` references; five warmed end-to-end repeats; `2e-4` maximum-error tolerance. Reports per-projection parity, combined time and peak VRAM.


## Stage 52 — complete sequential factorised Q/K/V composition at 16,384 tokens: PASS

- Q, K and V down+up paths all passed in one run on GTX 1650 (SM75), each compared independently against sequential PyTorch `F.linear` references.
- Q rank 512: max error `2.4795532e-5`, RMSE `1.2890121e-6`; K rank 256: max error `2.4795532e-5`, RMSE `1.4046205e-6`; V rank 512: max error `2.9563904e-5`, RMSE `1.7555146e-6`.
- All passed `2e-4`. Combined median time `6.675618 s`; peak allocated VRAM `2520.61 MiB`. Rank-specific scratch buffers are reused and all three projection outputs remain resident.

## Stage 53 — packed Q4_K factorised QKV output at 16,384 tokens: AWAITING TEST

- Added `debug/53_q4k_factorised_packed_qkv_16384_tokens.py`. Runs Q/K/V down+up sequentially and writes each up-projection directly into its offset in one contiguous `[16384,21504]` output buffer, using explicit output stride/offset in the Triton store.
- Checks each packed Q/K/V slice against its sequential PyTorch reference; five warmed repeats; `2e-4` tolerance; reports combined time and peak VRAM.


## Stage 53 — packed Q4_K factorised QKV output at 16,384 tokens: PASS

- Q/K/V all passed when written directly into one contiguous `[16384,21504]` output buffer using explicit output stride and per-projection offsets.
- Q max error `2.4795532e-5`, RMSE `1.2890121e-6`; K max error `2.4795532e-5`, RMSE `1.4046205e-6`; V max error `2.9563904e-5`, RMSE `1.7555146e-6`. All within `2e-4`.
- Combined median time `6.667489 s`; peak allocated VRAM `2184.61 MiB`. Packed output shape confirmed as `[16384,21504]`.

## Stage 54 — inspect attention head geometry and RoPE metadata: AWAITING TEST

- Added `debug/54_inspect_attention_geometry.py`. Reads GGUF metadata keys related to attention, head dimensions/counts, RoPE and context, and inventories attention/RoPE tensor GGUF and logical shapes. CPU-only; no model generation or CUDA allocation.
- This is a required architecture check before implementing attention: do not infer head count, head width, grouping, or RoPE layout from the 7,168-wide Q/K/V projection outputs alone.


## Stage 54 — attention tensor geometry inventory: PASS

- Inventory returned 299 attention/RoPE-related tensors across the model. Fused QKV projections have logical shape `[21504,5376]` (= three 7168-wide projections); factorised Q/K/V projections also exist in early blocks, with varying ranks.
- Every inspected Q/K normalization vector has 128 elements. Since each projection output is 7168 wide, `7168 / 128 = 56` is a strong candidate for 56 heads of width 128, but this is not yet confirmed by explicit model metadata or implementation semantics.
- `rope.inv_freq` has 16 elements. This suggests a partial rotary dimension may be used, but the exact rotary convention and dimension remain unconfirmed. Metadata filter returned an empty object, so no head-count metadata was recovered.

## Stage 55 — exact RoPE values and GGUF metadata key audit: AWAITING TEST

- Added `debug/55_inspect_rope_metadata_and_values.py`. Emits all GGUF metadata key names, relevant attention/RoPE metadata with field types and raw contents/parts, exact `rope.inv_freq` values, and fused/factorised attention block counts. CPU-only.
- Do not implement rotary embedding based only on the 16-element frequency tensor; establish frequency values, convention, and source implementation first.


## Stage 55 — exact RoPE frequencies and metadata audit: PASS

- GGUF contains only three global metadata keys (`GGUF.kv_count`, `GGUF.tensor_count`, `GGUF.version`); model config metadata is not embedded in this GGUF.
- `rope.inv_freq` contains 16 values matching `10000^(-i/16)`, i=0..15. This is consistent with `rope_freq_dim=16`, `rope_theta=10000`.
- Upstream HyperFlow-H3 transformer implementation confirms defaults `num_attention_heads=56`, `attention_head_dim=128`, `rope_freq_dim=16`, `rope_theta=10000`. It also confirms the factorised/fused projection variants are supported by the same attention path.
- Upstream Diffusers MiniMax-H3 implementation confirms full self-attention over one packed sequence; Q/K RMSNorm per head; 3-axis (t,h,w) RoPE; axis frequencies concatenated in t,h,w order, then duplicated; split-half rotation; only the leading `2 * 3 * 16 = 96` channels rotate, while the final 32 head channels pass through unchanged. RoPE is applied to Q and K after Q/K RMSNorm, not V.
- Projection geometry is 56*128=7168. Q/K norm vectors of length 128 are per-head RMSNorm weights. This now confirms 56 heads x 128 dimensions, not merely a hypothesis.
- Upstream references inspected: `Video-Rebirth/hyperflow-h3-flash/src/hyperflow_h3_flash/transformer.py` and `huggingface/diffusers/src/diffusers/models/transformers/transformer_minimax_h3.py`. These are architecture references only; no runtime dependency is added.

## Stage 56 — Triton partial 3-axis RoPE parity at 4096 tokens: AWAITING TEST

- Added `debug/56_triton_minimax_h3_partial_rope_4096_tokens.py` to compare a standalone Triton kernel against a PyTorch reference on CUDA/GTX 1650.
- Tests 56 heads x 128 dimensions, 96 rotary dimensions, 32 pass-through dimensions, t/h/w axis order, split-half rotation, and exact tail preservation. Uses synthetic positions and float32 inputs to isolate kernel correctness before integrating model projection dtypes or attention.


## Stage 56 — Triton partial 3-axis RoPE parity: PASS

- GTX 1650 / SM75, 4096 tokens, 56 heads x 128 dimensions. Triton matches PyTorch reference for 96 rotary dimensions with 32 pass-through dimensions.
- Maximum absolute error `4.7683716e-7`, RMSE `2.9787794e-8`; pass-through max error exactly `0.0`.
- Median kernel runtime `1.69184 ms`. This validates the isolated RoPE kernel, not the full attention operation.

## Stage 57 — fused Q/K RMSNorm + partial RoPE parity: AWAITING TEST

- Added `debug/57_triton_qk_rmsnorm_partial_rope_4096_tokens.py`. Tests Q and K independently using per-head RMSNorm (epsilon 1e-5), followed by the confirmed 3-axis 96-dimension split-half RoPE. Compares both outputs with a PyTorch reference and reports combined Q/K pair runtime.


## Stage 57 — fused Q/K RMSNorm + partial RoPE parity: PASS

- GTX 1650 / SM75, 4096 tokens, 56 heads x 128 dimensions. Both Q and K passed per-head RMSNorm followed by 96-dimension split-half RoPE; the final 32 dimensions remain unrotated.
- Q max abs error 1.9073486e-6, RMSE 5.0099761e-8; K max abs error 1.9073486e-6, RMSE 4.8413639e-8.
- Median paired Q+K kernel runtime 5.57056 ms. This confirms the fused normalization/RoPE operation against the isolated PyTorch reference; it does not yet validate attention.

## Stage 58 — full non-causal self-attention parity: AWAITING TEST

- Added debug/58_triton_full_self_attention_256_tokens.py to compare a standalone Triton full-sequence attention operation against PyTorch SDPA at 256 tokens, 56 heads x 128 dimensions.
- This is a bounded correctness test of the confirmed non-causal attention semantics, not the final long-sequence memory-efficient kernel. It checks numerical parity and reports warmed kernel runtime.


### Stage 58 — Triton compile correction

- First local attempt exposed a Triton type error: `tl.sqrt(D)` received the compile-time integer head dimension. Updated the kernel to construct a float32 scalar before `tl.sqrt`; attention dimensions and reference math are unchanged. Re-run required; numerical parity is not yet confirmed.


### Stage 58 — full non-causal self-attention parity: PASS

- GTX 1650 / SM75, 256 tokens, 56 heads x 128 dimensions. Triton output matched PyTorch SDPA: max absolute error `1.13249e-6`, RMSE `5.20605e-8`; median kernel time `16.802 ms`.
- Confirms the initial direct full-attention implementation's numerical correctness at a bounded sequence length. Its full score/probability intermediates are not a long-sequence memory strategy; next validate an online-softmax tiled implementation.


### Stage 59 — tiled online-softmax attention parity: PASS

- GTX 1650 / SM75, 256 tokens, 56 heads x 128 dimensions, K/V tile 64. Online-softmax Triton output matched PyTorch SDPA: max absolute error `9.23872e-7`, RMSE `5.13686e-8`; median kernel time `20.095 ms`.
- Confirms numerically correct tiled online-softmax attention at the bounded test length, without materializing the full attention score/probability matrix. Next extend the same kernel to 1,024 tokens.


### Stage 60 — tiled online-softmax attention at 1,024 tokens: PASS

- GTX 1650 / SM75, 1,024 tokens, 56 heads x 128 dimensions, K/V tile 64. Online-softmax attention matched PyTorch SDPA: max absolute error `7.15256e-7`, RMSE `3.76466e-8`; median kernel time `219.402 ms`.
- The same tiled kernel remains numerically accurate at 4x the Stage 59 sequence length. Next extend to 4,096 tokens to validate longer packed sequences and scaling.


### Stage 61 — tiled online-softmax attention at 4,096 tokens: PASS

- GTX 1650 / SM75, 4,096 tokens, 56 heads x 128 dimensions, K/V tile 64. Online-softmax attention matched PyTorch SDPA: max absolute error `5.96046e-7`, RMSE `3.22498e-8`; median kernel time `3.846 s`.
- Accuracy remains stable at 4x the Stage 60 sequence length. The next validation doubles the sequence to 8,192 tokens before attempting the full packed-sequence scale.


### Stage 62 — tiled online-softmax attention at 8,192 tokens: PASS

- GTX 1650 / SM75, 8,192 tokens, 56 heads x 128 dimensions, K/V tile 64. Online-softmax attention matched PyTorch SDPA: max absolute error `5.51343e-7`, RMSE `3.13881e-8`; median kernel time `18.322 s`.
- Accuracy remains stable. Runtime is about 4.77x Stage 61 for 2x tokens, consistent with the quadratic sequence-length cost of full attention. Next test 16,384 tokens, matching the largest sequence already used in the Q/K/V projection tests.


### Stage 63 — 16,384-token online-softmax attention: PASS, performance limitation identified

- GTX 1650 / SM75, 16,384 tokens, 56 heads x 128 dimensions, K/V tile 64. Matched PyTorch SDPA: max absolute error `5.21541e-7`, RMSE `3.08422e-8`; median kernel time `80.019 s`.
- Correctness is excellent, but this implementation is not suitable as the final attention kernel. It launches one program per query row and head, and each program rereads the full K/V sequence. This causes substantial redundant K/V traffic. Do not extend the current one-query-per-program benchmark to larger sequences.
- Next: implement a query-tiled FlashAttention-style kernel that processes multiple query rows per program and reuses each loaded K/V tile across those rows. Validate correctness and speed at a moderate sequence length before scaling further. Stage 63 confirms correctness at 16,384 tokens; it does not establish acceptable generation performance.


### Stage 64 — query-tiled attention first compile: resource-limit failure

- The first configuration (`BLOCK_Q=16`, `BLOCK_K=64`, 8 warps) did not launch: Triton requested 73,728 bytes shared memory, above the GTX 1650 SM75 limit of 65,536 bytes. This is a launch-resource failure, not an attention-correctness failure.
- Do not repeat this configuration. Stage 65 reduces the query tile to 8, K/V tile to 32, uses 4 warps and one pipeline stage, and starts at 256 tokens with three timing repeats to minimize test time.


### Stage 65 — query-tiled attention compile failure

- The reduced tile configuration still failed during Triton compilation at the `tl.dot` operation on GTX 1650 / SM75. The compact error excerpt does not expose the full compiler diagnostic, so the exact lowering constraint is not assumed.
- Avoid the dot-based path for now. Stage 66 replaces both dot operations with explicit FP32 reductions, reduces tiles to 4 queries x 16 keys, and keeps the test at 256 tokens with three timing repeats. This isolates correctness and compilation without another large resource request.


### Stage 66 — query-tiled online-softmax reduction attention: PASS

- GTX 1650 / SM75, 256 tokens, query tile 4 and key tile 16: max error `9.53674e-7`, RMSE `5.23322e-8`, median `17.723 ms`.
- Explicit FP32 reductions compile and match PyTorch SDPA. This avoids the failed `tl.dot` path and the earlier shared-memory overrun. Keep this conservative tile configuration for the next validation; do not enlarge tiles yet.

### Stage 67 — query-tiled reduction attention at 512 tokens: AWAITING TEST

- Added `debug/67_triton_query_tiled_reduction_attention_512_tokens.py`. Retains the Stage 66 kernel and 4x16 tiles; only sequence length changes to 512. Three timed repeats, compact JSON, PyTorch SDPA reference.


### Stage 67 — query-tiled reduction attention at 512 tokens: PASS

- GTX 1650 / SM75, 512 tokens, query tile 4 and key tile 16: max error `7.74860e-7`, RMSE `4.39499e-8`, median `70.988 ms`. Matches PyTorch SDPA. The conservative explicit-FP32-reduction configuration remains stable; only sequence length increased from Stage 66.

### Stage 68 — query-tiled reduction attention at 1,024 tokens: AWAITING TEST

- Added `debug/68_triton_query_tiled_reduction_attention_1024_tokens.py`. Exact Stage 67 kernel and 4x16 tiles; only sequence length changes to 1,024. Three timed repeats, compact JSON.


### Stage 68 — query-tiled reduction attention at 1,024 tokens: PASS

- GTX 1650 / SM75, 1,024 tokens, query tile 4 and key tile 16: max error `7.59959e-7`, RMSE `3.85960e-8`, median `202.072 ms`. Matches PyTorch SDPA. Numerical accuracy remains stable as sequence length doubles from 512.

### Stage 69 — query-tiled reduction attention at 2,048 tokens: AWAITING TEST

- Added `debug/69_triton_query_tiled_reduction_attention_2048_tokens.py`. Retains the validated Stage 68 kernel and 4x16 tiles; only sequence length changes to 2,048. Three timed repeats, compact JSON.


### Stage 69 — query-tiled reduction attention at 2,048 tokens: PASS

- GTX 1650 / SM75, 2,048 tokens, query tile 4 and key tile 16: max error `6.55651e-7`, RMSE `3.53393e-8`, median `813.902 ms`. Numerical agreement with PyTorch SDPA remains excellent. Runtime is approximately 4.03x Stage 68 when token count doubles, consistent with quadratic attention scaling.

### Stage 70 — query-tiled reduction attention at 4,096 tokens: AWAITING TEST

- Added `debug/70_triton_query_tiled_reduction_attention_4096_tokens.py`. Same validated kernel, 4x16 tiles, and three timed repeats; only sequence length changes to 4,096.


### Stage 70 — query-tiled reduction attention at 4,096 tokens: PASS

- GTX 1650 / SM75, 4,096 tokens, query tile 4 and key tile 16: max error `5.81145e-7`, RMSE `3.34457e-8`, median `3.27920 s`. Numerical agreement with PyTorch SDPA remains excellent. Doubling tokens from 2,048 increased runtime by approximately 4.03x, consistent with quadratic attention scaling.

### Stage 71 — query-tiled reduction attention at 8,192 tokens: AWAITING TEST

- Added `debug/71_triton_query_tiled_reduction_attention_8192_tokens.py`. Same validated kernel, 4x16 tiles, and three timed repeats; only sequence length changes to 8,192.


### Stage 71 — query-tiled reduction attention at 8,192 tokens: PASS

- GTX 1650 / SM75, 8,192 tokens, query tile 4 and key tile 16: max error `7.74860e-7`, RMSE `3.23503e-8`, median `13.3182 s`. Numerical agreement with PyTorch SDPA remains excellent. Doubling tokens from 4,096 increased runtime by approximately 4.06x, consistent with quadratic attention scaling.

### Stage 72 — query-tiled reduction attention at 16,384 tokens: AWAITING TEST

- Added `debug/72_triton_query_tiled_reduction_attention_16384_tokens.py`. Same validated kernel, 4x16 tiles, and three timed repeats; only sequence length changes to 16,384. Expected runtime is materially longer, around 53 seconds based on prior scaling; monitor completion normally.


### Stage 72 — query-tiled reduction attention at 16,384 tokens: PASS

- GTX 1650 / SM75, 16,384 tokens, query tile 4 and key tile 16: max error `6.03497e-7`, RMSE `3.19320e-8`, median `54.3786 s`. Excellent agreement with PyTorch SDPA. Runtime is approximately 4.09x Stage 71 when token count doubles, confirming the expected quadratic scaling.

### Stage 73 — query tile 8 performance comparison at 16,384 tokens: AWAITING TEST

- Added `debug/73_triton_query_tiled_reduction_attention_16384_tokens_bq8.py`. Keeps 16,384 tokens, key tile 16, FP32 explicit reductions, reference check, and timing repeats; changes only query tile from 4 to 8. This isolates whether larger query tiles improve K/V reuse and runtime on SM75.


## Stage 73 — query tile 8 performance comparison at 16,384 tokens: PASS

- GTX 1650 / SM75, 16,384 tokens, 56 heads x 128 dimensions, query tile 8 and key tile 16: max abs error `6.03497e-7`, RMSE `3.19320e-8`, median kernel time `56.9149 s`.
- Accuracy matches the query-tile-4 result, but query tile 8 is approximately 4.66% slower than Stage 72 (`54.3786 s`). It provides no performance benefit on this GPU. Retain the Stage 72 query-tile-4 / key-tile-16 kernel as the attention baseline; close isolated attention tile benchmarking here.
- Next development target is Stage 4 of the project plan: reconstruct one retained transformer block from the actual checkpoint tensor names/shapes and source equations. Establish the exact block mapping and contracts before implementing the integrated block; preserve original logical block indices and dropped-block behavior.


## Stage 74 — representative retained block tensor map: AWAITING TEST

- Added `debug/74_inspect_retained_block10_tensor_map.py` to inventory every stored tensor in actual GGUF block 10, report logical PyTorch shapes (reversing GGUF dimensions), quantization types and packed byte sizes, and validate every factorised down/up rank pairing.
- Block 10 is the representative target because its real factorised Q/K/V projections have already been independently validated. This diagnostic establishes the complete stored block inventory before reconstructing its forward path; it does not claim a transformer block has been implemented or validated.
- Output is one compact JSON line, capped at 32 tensor records; read-only, no CUDA allocation and no disk writes.
- After the result, map each stored tensor to the corresponding source module/operation and identify any missing or identity-only components before writing the first integrated block test.


## Stage 75 — block 10 AdaLN projection: AWAITING TEST

- Added `debug/75_block10_adaln_projection.py` using the actual block-10 BF16 AdaLN weight and bias from the canonical GGUF.
- Validates the reference FP32-SiLU → BF16 linear projection, the `[timestep, modality, six modulation groups, hidden]` reshape/order, and `timestep_index * 3 + token_tag` row selection against the source implementation.
- Uses two deterministic synthetic time embeddings; no model-wide loading, CUDA allocation, or disk writes. Emits one compact JSON line.
- Stage 74 confirms the block's six factorised linears and both RMSNorm vectors; this stage validates the block's conditioning path before assembling its attention and SwiGLU residual path.


### Stage 75 correction — BF16 byte storage

- First local run exposed that `GGUFReader` returns BF16 tensor payloads as `uint8` byte buffers, not `uint16` arrays. The original test's BF16 loader assumption was incorrect; this was a test-harness decoding error, not a checkpoint failure.
- Updated `debug/75_block10_adaln_projection.py` to validate the exact byte count and reinterpret the contiguous payload as little-endian 16-bit BF16 words before creating the PyTorch tensor. Stage 75 remains awaiting rerun.


## Stage 75 — block 10 AdaLN projection: PASS

- Corrected the GGUF BF16 byte-buffer loader and reran successfully. Actual weight `[96768,16]` and bias `[96768]` produced BF16 projection output.
- Verified six modulation groups, six timestep/modality rows and the `[6,5376]` group layout. Layout and row-index selection maximum absolute errors were both exactly `0.0`.
- Confirms the block's AdaLN projection and modality indexing match the reference. Does not yet validate the full transformer block.

## Stage 76 — block 10 SwiGLU MLP composition: AWAITING TEST

- Added `debug/76_block10_swiglu_mlp_composition.py`. Loads actual block-10 Q4_K FC1 down/up and Q6_K FC2 down/up factors, composes both low-rank projections, splits the packed FC1 result into value/gate halves, applies `SiLU(gate) * value`, then composes FC2.
- Runs a bounded 256-token CUDA forward and checks every intermediate/output shape and finiteness. Uses the existing GGUF dequantizer as the reference weight decoder; no model-wide load or disk writes.


## Stage 76 — block 10 SwiGLU MLP: PASS

- Actual block-10 factorised FC1 Q4_K → packed value/gate split → `SiLU(gate) * value` → factorised FC2 Q6_K completed for 256 tokens. Intermediate dimensions were `[256,512]`, `[256,28672]`, `[256,14336]`, `[256,512]`, output `[256,5376]`; output finite. Reported runtime 0.0952 s and peak CUDA allocation 176.06 MiB.
- Confirms the block's actual low-rank SwiGLU path executes end-to-end. Stage 77 now integrates this with AdaLN, QKV, QK RMSNorm, 3-axis RoPE, noncausal attention, output projection and both residuals.

## Stage 77 — integrated block 10 forward: AWAITING TEST

- Added `debug/77_block10_integrated_forward.py`: loads the actual block-10 GGUF parameters and executes the full pre-norm AdaLN transformer block for 128 packed tokens. Includes factorised Q/K/V and output projections, Q/K RMSNorm, 3-axis partial RoPE, noncausal SDPA, SwiGLU MLP and gated residuals.
- Checks output shape and finiteness; reports runtime and peak VRAM. Synthetic packed input, deterministic time embedding and position IDs; no model-wide load or disk writes.


### Stage 77 — integrated block-10 forward: initial run failed, corrected

The first integrated run exposed an AdaLN reshape bug: the projection emits `3 modalities × 6 modulation groups × 5,376 hidden = 96,768` values, not `6 × 5,376`. Stage 75 had already established the correct layout `[timestep, modality, group, hidden]` and row ordering `timestep_index * 3 + modality_tag`. Corrected Stage 77 now reshapes `[1,3,6,5376]`, permutes to `[6,1,3,5376]`, then flattens timestep/modality rows. The failed run did not validate the integrated block; rerun the corrected script before proceeding.

Stage 77 rerun exposed a second AdaLN issue: the BF16 activation was passed to FP32 copies of BF16 checkpoint weights. Corrected the projection to use BF16 activation, weight and bias, preserving the Stage 75 reference projection dtype. Awaiting rerun; no integrated-forward pass is claimed.


### Stage 77 — integrated block-10 forward: PASS

The corrected real-weight block-10 forward passed on the GTX 1650 at 128 tokens. AdaLN, norm1, factorised Q/K/V, Q/K RMSNorm, 3-axis RoPE, noncausal attention, factorised attention output, attention residual, norm2, factorised SwiGLU MLP and MLP residual all executed. Output `[128,5376]` finite; 0.0932 s; peak allocated VRAM 256.72 MiB. The AdaLN projection uses BF16 operands, and this exact execution completed successfully on the user's SM75 GPU. This confirms the current PyTorch path works here; it does not imply native BF16 tensor-core acceleration.

Stage 78 now scales the same integrated forward to 256 tokens to check attention/MLP growth and memory.


### Stage 78 — integrated block-10 forward at 256 tokens: PASS

The complete real-weight block-10 forward passed at 256 tokens on the GTX 1650. All operations from AdaLN through both residual paths completed; output `[256,5376]` finite. Runtime 0.1094 s; peak allocated VRAM 306.42 MiB. Compared with 128 tokens, runtime rose by 0.0162 s and peak allocation by 49.70 MiB. Stage 79 scales the same path to 512 tokens.


### Stage 79 — integrated block-10 forward at 512 tokens: PASS

The full real-weight block-10 path passed at 512 tokens on the GTX 1650. Output `[512,5376]` finite; runtime 0.1189 s; peak allocated VRAM 406.45 MiB. Relative to 256 tokens, the additional 256 tokens cost 100.03 MiB peak VRAM and 0.0095 s in this measured run. Stage 80 tests 1024 tokens; this remains a single-block validation, not full-sequence throughput.


### Stage 80 — integrated block-10 forward at 1024 tokens: PASS

The complete real-weight block-10 path passed at 1024 tokens on the GTX 1650. Output `[1024,5376]` finite; runtime 0.1848 s; peak allocated VRAM 608.53 MiB. Relative to 512 tokens, peak allocation rose 202.08 MiB and runtime 0.0659 s. Stage 81 advances to 2048 tokens to continue checking attention memory scaling.


### Stage 81 — integrated block-10 forward at 2048 tokens: PASS

The complete real-weight block-10 forward passed at 2048 tokens on the GTX 1650. Output `[2048,5376]` finite; runtime 0.3349 s; peak allocated VRAM 1006.67 MiB. Relative to 1024 tokens, peak allocation rose 398.14 MiB and runtime 0.1501 s. Stage 82 advances to 4096 tokens. This sequence-length ladder validates one block only; after this capacity check, return to architectural validation across additional actual blocks rather than continuing an open-ended token sweep.


### Stage 82 — integrated block-10 forward at 4096 tokens: PASS

The complete real-weight block-10 path passed at 4096 tokens on the GTX 1650. Output `[4096,5376]` finite; runtime 0.6965 s; peak allocated VRAM 1806.97 MiB. This completes the planned sequence-length capacity ladder (128–4096 tokens). Do not extend this ladder further. Next priority is mapping factor ranks and quant types across all 47 real transformer blocks so the engine can load each block correctly without assuming block 10's ranks.

### Stage 83 — all-block factor map: AWAITING TEST

`debug/83_all_block_factor_map.py` inventories each block's factorized projection ranks and quant types, grouping blocks with identical signatures. Its compact output will guide a generic block loader and representative cross-block forward validation.


### Stage 83 — all-block factor map: PASS

The actual GGUF contains 47 indexed block namespaces (0–46). Factorized projection signatures vary substantially: block 1 uses Q6_K factors; blocks 2–20 have varied Q4_K/Q6_K ranks; block 10 is not representative of the whole stack. Block 46 exposes only an `mlp.fc2` factor pair in this inventory. Twenty-nine namespaces returned an empty factor signature, including 0, 3, 5, 18, 21–45. This does **not** establish that those blocks are dropped or identities: Stage 83 only records factor pairs and a small allowlist of non-factor tensors, so it may have omitted ordinary/fused tensor names. Do not infer block execution or dropped-block mapping from this result.

### Stage 84 — raw tensor inventory: AWAITING TEST

`debug/84_raw_block_tensor_inventory.py` reports tensor counts/types for all 47 block namespaces and full tensor names/shapes/types for representative factor-bearing and factor-empty blocks (0, 1, 2, 3, 4, 10, 18, 19, 46). This resolves whether empty factor signatures mean identity/dropped blocks, alternate tensor naming, or a different block structure before building a generic loader.


### Stage 84 — raw tensor inventory: PASS

The inventory resolves the apparent empty signatures: all 47 block namespaces are populated. There are two primary layouts plus a hybrid:

- Fused dense blocks (10 tensors): block 0 has Q6_K fused `attn.qkv_proj`, dense `attn.out_proj`, `mlp.fc1`, and `mlp.fc2`; block 3 has Q4_K attention/FC1 and Q6_K FC2; block 5 and blocks 21–44 share the 10-tensor layout; block 18 uses Q4_K attention/FC1 and Q6_K FC2; block 45 uses Q6_K attention/FC2.
- Factorized blocks (18 tensors): blocks 1–2 and 4–17, 19–20, with variable ranks and mixed Q4_K/Q6_K factors.
- Hybrid block 46 (11 tensors): fused Q6_K QKV, attention output and FC1, but factorized Q6_K FC2 (rank 3072).

Every block contains AdaLN, Q/K norms, norm1 and norm2. The previous empty factor signatures meant fused weights, not dropped blocks. The generic loader must dispatch by tensor presence and handle fused, factorized, and hybrid projection layouts independently.

### Stage 85 — fused block-0 integrated forward: AWAITING TEST

`debug/85_block0_fused_integrated_forward.py` tests the full block-0 path with its real Q6_K fused QKV and dense output/MLP projections. It verifies decoded dense weight orientation before execution. This is the first integrated validation of the fused layout.


### Stage 85 — fused block-0 integrated forward: PASS

The complete fused block-0 path passed on the GTX 1650 at 128 tokens. Real Q6_K fused QKV, attention output, FC1 and FC2 produced finite `[128,5376]` output. Runtime 4.4021 s; peak allocated VRAM 643.87 MiB. This validates the fused layout at block 0, but not the hybrid or all-factorized dispatch paths. Stage 86 targets hybrid block 46.

### Stage 86 — hybrid block-46 integrated forward: AWAITING TEST

`debug/86_block46_hybrid_integrated_forward.py` exercises block 46's real Q6_K fused QKV, attention output and FC1 together with its Q6_K factorized FC2 (rank 3072). This checks mixed projection dispatch within one actual block; it does not infer numerical parity against the upstream full model.


Stage 86 first run exposed an incorrect FC2-down input dimension in the diagnostic: the actual factorized FC2 maps the MLP inner width 14336 to rank 3072, then rank 3072 to hidden width 5376. The first attempt incorrectly used hidden width 5376 as FC2-down input, so its raw-byte validation correctly rejected the tensor. Corrected Stage 86 now validates down as `[3072,14336]` and up as `[5376,3072]`; result remains awaiting rerun.


### Stage 86 — hybrid block-46 integrated forward: PASS

The complete hybrid block-46 path passed on the GTX 1650 at 128 tokens. Fused Q6_K QKV, attention output and FC1 plus factorized Q6_K FC2 (down `[3072,14336]`, up `[5376,3072]`) produced finite `[128,5376]` output. Runtime 3.1952 s; peak allocated VRAM 643.87 MiB. The fused, factorized and hybrid layouts have now each had an integrated representative pass. Stage 87 targets an all-factorized block with Q6_K factors and independent ranks.

### Stage 87 — all-factorized block-1 integrated forward: AWAITING TEST

`debug/87_block1_integrated_forward.py` tests block 1, where all six projections are factorized Q6_K with distinct ranks: Q/K 768, V 1024, attention output 1792, FC1 1792 and FC2 2560. It validates generic per-projection rank and quant dispatch rather than reusing block-10 assumptions.


### Stage 87 — all-factorized block-1 integrated forward: PASS

Block 1's complete all-factorized Q6_K path passed on the GTX 1650 at 128 tokens. Q/K ranks 768, V 1024, attention output 1792, FC1 1792 and FC2 2560; finite `[128,5376]` output. Runtime 0.1095 s; peak allocated VRAM 703.97 MiB. Stage 88 now tests a different mixed layout: factorized Q/K/V/output/FC1 with dense Q6_K FC2 in block 2.

### Stage 88 — block-2 factorized-attention/dense-FC2 integrated forward: AWAITING TEST

`debug/88_block2_mixed_integrated_forward.py` tests Q4_K factorized attention Q/K/V/output and FC1 at their actual ranks (1792, 1792, 1792, 2304 and 3328), followed by the real dense Q6_K FC2. This validates a distinct mixed projection layout.


### Stage 88 — block-2 mixed factorized/dense integrated forward: PASS

Block 2 passed at 128 tokens with Q4_K factorized Q/K/V, attention output and FC1 (actual ranks 1792, 1792, 1792, 2304 and 3328), followed by dense Q6_K FC2. Output `[128,5376]` finite; runtime 0.7711 s; peak VRAM 1164.47 MiB.

### Stage 89 — block-3 fused mixed-quant integrated forward: AWAITING TEST

`debug/89_block3_fused_mixed_integrated_forward.py` tests the fused block-3 layout using Q4_K fused QKV, attention output and FC1, with dense Q6_K FC2. This adds a fused Q4_K path distinct from the all-Q6_K block-0 test.


### Stage 89 — block-3 fused mixed-quant integrated forward: PASS

Block 3's fused Q4_K QKV, attention output and FC1 plus dense Q6_K FC2 passed at 128 tokens. Output `[128,5376]` finite; runtime 3.1175 s; peak VRAM 643.87 MiB. This confirms the fused path with mixed quant types.

### Stage 90 — complete 47-block projection dispatch manifest: AWAITING TEST

`debug/90_all_block_dispatch_manifest.py` derives each block's layout directly from tensor presence, records fused/factorized QKV, dense/factorized output/FC1/FC2, factor ranks and quant types, and verifies all shared block tensors. It produces one compact JSON record so the generic loader can be implemented from the full checkpoint map rather than a few representative blocks.


### Stage 89 — block-3 fused mixed-quant integrated forward: PASS

Block 3's fused Q4_K QKV, attention output and FC1 plus dense Q6_K FC2 passed at 128 tokens. Output `[128,5376]` finite; runtime 3.1175 s; peak VRAM 643.87 MiB.

### Stage 90 — full 47-block dispatch manifest: INVALID SCRIPT, CORRECTED

The first manifest run reported 30 fused and 17 incomplete layouts with all projection outputs missing. This was a diagnostic bug: projection existence checks omitted the per-block `blocks.{i}.` prefix, and factorized Q/K/V detection incorrectly searched for dense `.weight` instead of `.down.weight`/`.up.weight`. It is not evidence of missing checkpoint tensors. The script is corrected to use fully qualified keys and detect both dense and factorized pairs; rerun the same `debug/90_all_block_dispatch_manifest.py`.


### Stage 90 — checkpoint-wide layout census: PASS; rank-axis correction applied

Corrected Stage 90 run found all 47 block namespaces, no missing shared tensors, and four layout families: 29 fused/dense/dense/dense; 16 factorized/factorized/factorized/factorized; one factorized/factorized/factorized/dense; one fused/dense/dense/factorized. Quantization maps consistently: block 0 all Q6_K; blocks 1–2 and 4–44 use Q4_K attention/FC1 with Q6_K FC2 (except block 3 fused Q4_K attention/FC1); block 45 all Q6_K; block 46 Q6_K fused attention/FC1 and factorized Q6_K FC2. No shared tensors are missing.

The initial corrected output reported factor ranks using `shape[0]`, which is the input axis in GGUF's reversed dimension order. Updated Stage 90 to use `shape[-1]` for the down-factor rank. Layout/quant census is already valid; rerun to verify corrected rank metadata before freezing the dispatch manifest.


### Stage 90 — all-block dispatch census and rank validation

The rerun confirms all 47 blocks and all shared tensors. Layout counts: 29 fused/dense/dense/dense, 16 fully factorized, one factorized/factorized/factorized/dense, and one fused/dense/dense/factorized. QKV factor ranks are now correctly reported (e.g. block 1 Q/K/V 768/768/1024; block 2 1792/1792/1792; ranks vary by block). The rerun exposed a remaining diagnostic-only bug: the generic out/FC1/FC2 rank reader still used `shape[0]`; it has now been corrected to `shape[-1]`, consistent with the QKV rank reader. Rerun Stage 90 once more to validate all six factor ranks before using the manifest in a loader. The census itself is valid; no missing shared tensors or unsupported layouts were found.


### Stage 90 — final checkpoint-wide dispatch manifest: PASS

Final Stage 90 output confirms all 47 blocks, four layouts, and zero missing shared tensors. Layout counts: 29 fused/dense/dense/dense; 16 fully factorized; one factorized/factorized/factorized/dense; one fused/dense/dense/factorized. Factor ranks are now correct on all six factorized projection families and vary per block (e.g. block 1 Q/K/V/out/FC1/FC2 = 768/768/1024/1792/1792/2560; block 2 = 1792/1792/1792/2304/3328/dense; block 46 FC2 rank 3072). This closes checkpoint inventory and dispatch discovery.

### Stage 91 — generic projection loader added; local smoke pending

Added `runtime/h3_block_loader.py`. It builds each block's dispatch from tensor presence, supports fused QKV, dense projections, and streamed factorized down/up linears without merging factors. Quantized matrices are decoded one projection at a time. Added `debug/91_generic_block_loader_smoke.py` to instantiate all 47 block descriptors and execute QKV/out/FC1/FC2 projections for representative fully-factorized, mixed, fused, and hybrid blocks (1, 2, 3, 46). Await the actual GTX 1650 result before treating runtime projection loading as validated.


## 2026-12-13 — Stage 90 complete; transformer implementation begins

- Corrected Stage 90 manifest passed on the local GGUF: all 47 blocks, four projection-layout families (29 fused/dense/dense/dense; 16 fully factorised; one factorised/factorised/factorised/dense; one fused/dense/dense/factorised), and no missing shared tensors.
- The final rank census confirms genuinely variable per-projection ranks. Examples: block 1 Q/K/V 768/768/1024, output/FC1/FC2 1792/1792/2560; block 2 Q/K/V 1792 each, output 2304 and FC1 3328; block 4 Q/K/V 256/256/512, output 256, FC1 512, FC2 1024; block 46 factorised FC2 rank 3072. Never infer rank from block index or use one global rank.
- Stage 90's first rank reads were corrected to use the GGUF down-projection rank axis. The final user-supplied manifest is the authoritative pass.
- Stage 90 projection-case integration also passed: factorised block 1, mixed factorised/dense block 2, fused block 3, and hybrid block 46; 9.492 s and 596.28 MiB peak VRAM.
- Added `engine/block_dispatch.py`: reusable checkpoint-driven descriptors for fused/factorised QKV and dense/factorised output/FC1/FC2 projections, with shape compatibility and shared-tensor validation. Q/K/V factor descriptors and individual ranks are retained rather than flattened into a guessed common rank.
- Added `debug/91_checkpoint_block_dispatch.py` to validate the reusable dispatcher against the actual local GGUF. This is pushed but awaits local execution; do not mark Stage 91 passed until its JSON result arrives.

### Full product roadmap — still required

The target remains a complete standalone FL2VA generator, not a block-test suite:
1. Full transformer: checkpoint-driven block stack, modality projections and token refiner, two-time embedding/AdaLN, 3-axis RoPE, joint noncausal attention, SwiGLU, output normalization/projections and video/audio split.
2. Conditioning and pipeline: Qwen3-VL text conditioning, latent preparation, packed multimodal sequence/index construction, HyperFlow (t,r) schedule, iterative transformer evaluation and scheduler updates.
3. Decoders and generation: video/audio VAE integration, muxed output, T2VA baseline, then image conditioning.
4. Runtime: 4-GB-aware loading/offload/block streaming, memory-bounded MLP and attention, progress/abort, measured Triton kernels.
5. LoRA: compatible adapter discovery, mapping to logical projections, scale/enable/unload and numerical validation.
6. Validate actual end-to-end output, then resolution and duration scaling toward 512x288 at 24 FPS and up to 20 seconds. No duration or step support is claimed before tests.
All runtime code remains standalone; no ComfyUI, Diffusers or HyperFlow imports.


## 2026-12-13 — Stage 91 PASS; first transformer block implementation

- User supplied Stage 91 result: `status=ok`, all 47 blocks dispatched, four layout families correctly detected. Factorised projection ranks match the corrected Stage 90 census; block 1 ranks Q/K/V 768/768/1024, output/FC1/FC2 1792/1792/2560; block 2 output/FC1 2304/3328; block 46 FC2 3072.
- Stage 91 is a reusable dispatcher validation, not a full transformer pass.
- Added `engine/transformer_block.py`: standalone MiniMax-H3 HyperFlow block math with injected projection, attention and RoPE backends. Includes two-time embedding interpolation, 18-way modality AdaLN selection, RMSNorm, QKV split, Q/K normalization, RoPE hook, noncausal attention hook, attention residual and SwiGLU MLP residual.
- AdaLN uses checkpoint logical projection shape [18*5376,16] and three modality banks × six modulation vectors. Two-time embeddings are [tokens,16]. Confirm exact source/checkpoint conventions with subsequent real-tensor integration; this is a component implementation, not yet a validated full forward.
- Added `debug/92_h3_transformer_block_contract.py` for a synthetic integrated block contract. Awaiting local execution. It is not a real GGUF transformer pass.
- Project target name is **MiniMax-H3 HyperFlow FL2VA**. Do not shorten or rename the product in user-facing updates.

### Remaining product scope (not optional)
Complete the actual standalone MiniMax-H3 HyperFlow FL2VA system: full 47-block transformer and retained/dropped block mapping; video/audio/text input projections and token refiner; packed multimodal sequence/index construction; two-time HyperFlow conditioning and schedule; video/audio output heads; Qwen3-VL conditioning; video/audio VAEs; low-VRAM streaming/offload and Triton quantized execution; first-class LoRA; generation/muxing and measured resolution/duration validation. Stage-level block tests are component checks only. The first end-to-end milestone is text-to-audio-video generation.


## Stage 92 result and Stage 93 transformer stack

- User ran Stage 92 on CUDA: `status=ok`, 8 tokens, 56 heads × 128, output [8,5376], finite. This validates the synthetic integrated single-block contract only; it does not yet prove real GGUF weight loading or full model execution.
- Extended `engine/transformer_block.py` with `MiniMaxH3HyperFlowTransformer`: iterates logical block indices, preserves original indices, and treats explicitly declared dropped blocks as identity. It requires an exact retained-block map and rejects invalid/missing indices.
- RoPE callback now receives explicit `cos` and `sin` tensors from `BlockInputs`; the earlier callback omitted these arguments and was insufficient for actual 3-axis RoPE integration.
- Added `debug/93_transformer_stack_contract.py`: synthetic 3-logical-block stack, two retained positions and one identity/dropped position, exercising the same block implementation and checking finite output. Awaiting local execution.
- Next major integration after stack contract: real GGUF tensor materialization and projection backend binding. Do not present synthetic stack success as full MiniMax-H3 HyperFlow FL2VA execution.


## Stage 93 result, upstream AdaLN correction, and real GGUF block runtime

- User ran Stage 93 on CUDA: `status=ok`, logical stack 3, retained 2, dropped identity index 1, 4 tokens, output [4,5376], finite.
- Before using the synthetic block as a real model implementation, the upstream MiniMax-H3 and HyperFlow forward paths were inspected directly. This revealed that AdaLN modulation is not indexed by a token-local modality selector alone.
- Correct packed-sequence rule: the AdaLN linear projects each distinct timestep embedding to `[T, 18*hidden]`, then reshapes to `[T*3, 6, hidden]`. Each packed token selects its row with `adaln_indices = timestep_indices * 3 + token_tags`. The six groups are ordered shift_msa, scale_msa, gate_msa, shift_mlp, scale_mlp, gate_mlp.
- Corrected `BlockInputs` to carry `temb=[num_timestep_pairs,16]` and packed-token `adaln_indices`; corrected the block to project AdaLN once per distinct timestep set and select rows for tokens. AdaLN activation remains at the time-embedding precision and casts to the checkpoint projection dtype before its linear, matching upstream.
- Corrected the earlier stale architecture note: attention geometry is 56 heads × 128 (7168), not 42 heads.
- Added `runtime/h3_transformer_runtime.py`, binding actual GGUF shared BF16 parameters and the existing checkpoint-driven `H3BlockDispatch` projection loader to the standalone transformer block. It uses noncausal SDPA and explicit 3-axis RoPE inputs. Quantized projection weights are decoded one projection at a time; factorized linears remain two separate projections.
- Added `debug/94_real_gguf_transformer_block.py`: executes one actual checkpoint block (block 10) through the new runtime using real GGUF projection and normalization/AdaLN weights, two timestep pairs and six packed modality rows. This is the first test of the reusable runtime against real checkpoint weights, not full 47-block or end-to-end FL2VA generation.
- Stages 92 and 93 passed their original synthetic contracts; their scripts were updated to use the corrected packed AdaLN index API. Stage 94 is awaiting local execution.


## Stage 94 PASS and Stage 95 Triton projection integration

- User ran Stage 94 on CUDA using the actual GGUF block 10: all four projection groups were factorized; ranks Q/K/V=512/256/512, output=512, FC1=512, FC2=512. Six packed tokens, two timestep pairs, output [6,5376] finite, 0.654 s, peak allocated VRAM 70.64 MiB.
- This validates the real-weight single-block forward for block 10. It does not validate all 47 blocks or end-to-end FL2VA.
- Added `runtime/h3_triton_gemm.py`: standalone SM75 Triton fused Q4_K/Q6_K decode+linear kernels based on the already parity-validated kernels. Supports arbitrary output rows and token rows in groups of four.
- Updated `runtime/h3_block_loader.py`: CUDA Q4_K/Q6_K dense projections and factorized down/up projections now dispatch to Triton; CPU and unsupported formats retain the reference dequantize/F.linear fallback. Fused QKV uses the same projection dispatch path.
- Added Stage 95 `debug/95_real_gguf_triton_projection_parity.py`: compares actual block-10 Q/K/V, attention output, FC1 and FC2 Triton projections against GGUF reference dequantization at six tokens. Awaiting local execution.
- Important: Stage 94 was executed before the Triton backend was wired in; Stage 95 validates the new backend independently before rerunning the real block forward through it.

## Stage 95 PASS and Stage 96

- Stage 95 passed on actual block-10 checkpoint projections: Q/K/V/output/FC1 Q4_K and FC2 Q6_K, six tokens. All six Triton outputs matched reference GGUF dequantization; maximum absolute error ranged 1.24e-5 to 1.91e-5, RMSE 1.22e-6 to 3.28e-6. Total 2.454 s, peak VRAM 65.82 MiB.
- This confirms the newly wired Triton fused decode+linear path for the real factorized projections in block 10. It does not yet prove the full block runtime path or all checkpoint layouts.
- Added Stage 96 `debug/96_real_gguf_triton_transformer_block.py`: reruns the complete actual block-10 forward with the Triton projection backend enabled. It reports output shape, finite status, elapsed time and peak VRAM. Awaiting local result.

## Stage 96 PASS and Stage 97

- Stage 96 passed: complete actual GGUF block 10 forward using the integrated Triton Q4_K/Q6_K projection backend. Six tokens, two timestep pairs, output [6,5376] finite; 0.314 s and 22.52 MiB peak VRAM.
- Compared with Stage 94's reference projection path, the measured block forward was 0.654 s / 70.64 MiB; Stage 96 measured 0.314 s / 22.52 MiB. These are individual reported runs, not a controlled repeated benchmark, but show the integrated backend is functioning and substantially reduces temporary VRAM in this test.
- Added Stage 97 `debug/97_gguf_47_block_inventory.py`: constructs dispatch metadata for every actual GGUF block index 0–46, verifies no index gaps and emits compact layout counts plus per-block layout/rank metadata. Awaiting execution.
- Do not yet infer original 50-layer logical indices from compressed GGUF names alone. Verify the upstream dropped-block mapping before building the complete logical stack.

## Stage 97 PASS and Stage 98

- Stage 97 passed against the actual GGUF: all 47 block indices 0–46 are present and dispatch construction succeeds for every block.
- Layout counts: 29 fused/dense/dense/dense; 16 factorized/factorized/factorized/factorized; one factorized/factorized/factorized/dense; one fused/dense/dense/factorized. Variable ranks were reported, including block 46 FC2 rank 3072 and block 2's mixed dense FC2.
- Added Stage 98 `debug/98_real_gguf_triton_layout_forwards.py`: executes actual blocks 0, 2 and 46 through the Triton-enabled runtime, covering fused dense, mixed factorized/dense and hybrid factorized FC2 layouts. It frees each block before loading the next and reports per-block peak VRAM. Awaiting local execution.
- The inventory confirms checkpoint indices are contiguous 0–46, but does not reveal which original 50-layer logical positions were dropped. Keep logical-index mapping unresolved until the source config/checkpoint metadata provides it.

## Stage 98 PASS and Stage 99

- Stage 98 passed complete real-weight Triton forwards across the three remaining layout families: block 0 fused/dense/dense/dense (135.22 MiB peak), block 2 factorized/factorized/factorized/dense (75.37 MiB), and block 46 fused/dense/dense/factorized (135.22 MiB). All outputs were finite [6,5376]; total elapsed 3.063 s.
- Combined with Stage 96 block 10, every checkpoint projection layout family now has at least one complete real-weight forward validation.
- Added Stage 99 `debug/99_stream_all_gguf_blocks.py`: applies all 47 checkpoint blocks sequentially to the same six-token hidden state, constructing and releasing each CUDA block runtime before loading the next. It reports total time, peak allocated VRAM and final finite output. This is a compressed-checkpoint sequential execution test; it does not claim the original 50-layer logical mapping or real multimodal end-to-end inputs. Awaiting execution.

## Stage 99 PASS and Stage 100

- Stage 99 passed sequential execution through all 47 actual GGUF checkpoint blocks in index order 0–46. Final hidden output was finite with shape [6,5376]; elapsed 22.281 s; peak CUDA allocation 135.22 MiB.
- This validates a complete 47-block sequential checkpoint pass with one block runtime resident at a time. It remains a six-token synthetic hidden-state test, not full model inference or proof of the upstream 50-layer logical mapping.
- Stage 100 will inspect and encode the original logical-layer-to-checkpoint-block mapping, including any omitted identity layers, before constructing the model-level stack. Do not assume compressed indices 0–46 are identical to logical indices 0–46.

## Stage 99 execution result

- PASS: all 47 stored GGUF checkpoint blocks executed sequentially in index order 0–46. Final hidden state [6,5376] was finite. Elapsed 22.281 s; peak CUDA allocation 135.22 MiB.
- Confirms the current per-block construction/release strategy can execute the entire stored block sequence for a six-token synthetic input without accumulating block weights on CUDA.
- Scope remains block-stack validation only. It does not validate multimodal token packing, full-sequence attention, model input/output heads, sampler, Qwen3-VL, either VAE, or audio/video decoding.

## Stage 100 — attention backend integration

- The tested online-softmax Triton attention implementation (BQ4/BK16, SM75) is not yet used by `H3BlockRuntime`, which currently calls PyTorch SDPA.
- Next implementation integrates the validated kernel behind the runtime attention callback and keeps SDPA as a reference/fallback path. Validate parity on a real GGUF block before applying it to long packed FL2VA sequences.
- Logical mapping remains evidence-gated: upstream source defines `num_layers=50` and accepts a configurable `dropped_blocks` list, but the public source tree does not establish this checkpoint's exact list. The GGUF reader preserves tensor names; its contiguous namespaces `blocks.0`–`blocks.46` alone do not prove whether the conversion renumbered retained blocks. Inspect the model's shipped config and GGUF conversion provenance before fixing the logical map.


## Stage 100 — Triton attention runtime integration (awaiting parity test)

- Added `runtime/h3_triton_attention.py`, a reusable SM75 BQ4/BK16 online-softmax kernel based on the previously validated Stage 66–73 implementation.
- `H3BlockRuntime` now accepts `attention_backend="sdpa"` or `"triton"`. SDPA remains the default/reference until real-checkpoint parity is confirmed; the Triton path uses contiguous [tokens, heads, 128] Q/K/V and returns the same shape.
- Added `debug/100_real_gguf_triton_attention_parity.py`: compares complete real block-10 output with SDPA versus Triton attention at 256 tokens and reports max error, RMSE, and peak VRAM.
- Upstream source inspection: `HyperFlowH3FlashTransformer3DModel` declares 50 layers and configurable `dropped_blocks`; its public source code does not hard-code a specific dropped list. The GGUF reader strips only the model prefix and preserves tensor names. Therefore the exact 47-to-50 mapping must come from the shipped model config/conversion provenance, not an assumed dropped index.
- Do not make Triton the default or claim runtime parity until Stage 100 passes. End-to-end FL2VA remains outstanding.


## Stage 100 result

- Real GGUF block 10, 256 tokens, Triton online-softmax path produced finite [256,5376] output.
- SDPA vs Triton complete-block comparison: max absolute error 0.125; RMSE 0.00049246. Peak allocations: SDPA 142.23 MiB, Triton 147.48 MiB.
- This is encouraging but not a parity sign-off: Stage 100 did not report output RMS/normalized RMSE, and Triton used about 5.25 MiB more peak allocation. Keep SDPA as default pending long-sequence parity.
- Stage 101 adds a 4096-token real block-10 comparison and reports reference RMS plus normalized RMSE.


## Stage 101 PASS — integrated Triton attention numerical parity

- Real GGUF block 10 at 4,096 tokens completed with finite FP32 output using the integrated Triton BQ4/BK16 online-softmax backend.
- SDPA comparison: max absolute error 0.2265625; RMSE 0.0008484125; reference RMS 666.3441; normalized RMSE 1.27323e-6. This is strong full-block numerical agreement at the tested sequence length.
- Peak allocated VRAM: SDPA 2,059.41 MiB; Triton 2,143.41 MiB (Triton +84.00 MiB). Correctness is validated, but Triton has no memory advantage in this test. Keep SDPA as the default/reference; Triton remains selectable.
- Stage 102 adds a streamed 47-block real-GGUF pass using Triton attention at 128 tokens. It validates that the integrated backend survives the entire stored block sequence with one block runtime resident at a time; it remains synthetic-input component validation, not full FL2VA generation.


## Stage 102 PASS — full stored block sequence with Triton attention

- All 47 real GGUF blocks executed sequentially at 128 tokens using integrated Triton BQ4/BK16 attention. Output [128,5376] finite; elapsed 52.606 s; peak CUDA allocation 183.89 MiB.
- User observed Windows system RAM reach 15.7/15.9 GB during the run. This is a critical host-memory warning despite low CUDA allocation. Do not increase token count or begin full multimodal inference until host-memory pressure is understood and controlled.
- The current script keeps the GGUFReader and tensor metadata map alive for the entire run. Projection kernels also access memory-mapped GGUF tensor payloads and make bounded host-side copies. The run's final system RAM figure alone cannot distinguish file-backed working-set growth from private allocations.
- Stage 103 profiles system available RAM, process working set and process private bytes before/after reader creation, tensor indexing and every eight streamed blocks. This is a measurement-only diagnostic; it does not claim a memory fix.


## Stage 103 result / Stage 104 host-copy reduction

- Stage 103 completed the same 47-block, 128-token stack in 42.025 s with 183.89 MiB peak CUDA allocation and finite output.
- System RAM rose from 11.36 GB used / 4.50 GB available before GGUF reading to 15.35 GB used / 0.51 GB available after block 47. Growth occurred during streamed block execution.
- The process working-set/private counters incorrectly reported 0.0 GB throughout, so Stage 103 cannot distinguish process-private growth from file-backed cache. Do not treat those counters as valid evidence.
- Code inspection found an avoidable full-size host copy in `triton_linear`: the mapped GGUF payload was converted to a contiguous NumPy view, copied again with `.copy()`, then transferred to CUDA. The Triton kernel only reads this buffer.
- Stage 104 removes that duplicate host copy by creating the CPU tensor as a view of the mapped payload and transferring it directly to CUDA, then releasing the temporary NumPy reference. The mapped source is read-only and is not mutated.
- This is a targeted memory reduction, not yet a measured RAM fix. No additional profiling-only stage is being added. Validate it during the next meaningful model/runtime execution rather than running another isolated 47-block diagnostic.
- Full FL2VA generation remains the objective; this change does not claim end-to-end readiness.


## Stage 105 — standalone two-time sampling schedule

- Added `engine/schedule.py`, a standalone port of the upstream HyperFlow H3 schedule primitives: canonical 4/6/8-step sigma grids, video/audio rational sigma shifts (12/3), and packed-row (t,r) pair construction with conditioning-row pinning.
- No Diffusers or HyperFlow runtime imports were introduced.
- The schedule API rejects zero/negative steps. Canonical grids remain the upstream-supported 4/6/8 choices; arbitrary custom sigma sequences can be passed to `shift_sigmas` and are not silently fabricated.
- This implements the sampler's time-plan layer only. It is not yet wired to a real timestep embedder, packed latent transformer input, Euler update, or VAE decode. No generation success is claimed.



## Stage 106 — standalone HyperFlow timestep embedding

- Added `engine/time_embedding.py` implementing the exact unscaled sinusoidal timestep projection (256 dimensions, cos-then-sin, downscale frequency shift 0) and the two independent timestep MLPs (256 → 5376 → 16).
- Implements the HyperFlow endpoint blend `emb_t + 0.25 * (emb_r - emb_t)`, producing the `[num_time_pairs,16]` tensor consumed by the existing AdaLN block path.
- Weight tensors are injected explicitly; the module does not guess GGUF tensor names or materialize model weights. This keeps checkpoint mapping separate until exact GGUF names/shapes are verified.
- No Diffusers/HyperFlow imports and no profiling-only test added. This is a real conditioning component, not end-to-end generation.


## Stage 107 — packed multimodal sequence assembly

- Added `engine/packed_sequence.py` to assemble projected video, text and audio rows into the single packed H3 transformer sequence.
- The caller supplies explicit modality row indices and per-row (t,h,w) RoPE positions. The assembler emits packed hidden rows, modality tags (video=0, text=1, audio=2), positions, and retains each modality's packed indices.
- It rejects overlapping, out-of-range, incomplete or padded layouts rather than silently guessing an ordering. It also provides output-row extraction in original modality order.
- This is the packed layout layer; checkpoint projections, token-refiner weights, logical block mapping, Euler integration and VAE decode are still being integrated. No generation pass claimed.


## Stage 108 — modality input and output projection math

- Added `engine/transformer_io.py` for the three model input projections: patchified video (96 → 5376), audio (32 → 5376), and Qwen text context (5120 → 5376), with the text-refiner supplied as an explicit callback.
- Added the shared timestep-conditioned final RMSNorm and both packed-sequence output heads (5376 → 96 video, 5376 → 32 audio).
- Weight tensors are explicit inputs; this module does not assume GGUF tensor names or silently decode weights. The final heads run across packed rows, with modality selection handled by Stage 107.
- Still outstanding: standalone token-refiner block execution, exact GGUF tensor-name mapping for top-level modules, retained-block logical mapping, Euler updates, and VAE integration. No generation pass claimed.


## Stage 109 — standalone text token refiner

- Added `engine/token_refiner.py` implementing the two pre-norm text-refiner layers: full non-causal self-attention without RoPE/AdaLN, Q/K RMSNorm, SwiGLU feed-forward, residuals, and final RMSNorm.
- Projection execution and attention are injected so the refiner can reuse the standalone quantized GGUF/Triton backend without importing Diffusers.
- Enforces the architecture's two refiner layers and H3 dimensions. Exact GGUF tensor binding for these layers remains pending the top-level tensor inventory.


## Stage 110 — two-schedule Euler sampler

- Added `engine/sampler.py` with the MiniMax-H3 data-ward velocity Euler update and the equivalent x_t/x0 blend form, plus optional stochastic re-noising.
- Video and audio receive independent sigma pairs, timesteps and random generators. Only generated rows are updated; leading video conditioning and audio reference rows remain unchanged.
- Update arithmetic follows the upstream MiniMax-H3 scheduler semantics, including float32 computation for fp16/bf16 samples. The update form and stochastic mode are explicit rather than guessed from an uninspected scheduler config.
- The sampler is not yet wired into a full model execution loop or VAE decode.


## Stage 111 — video patchification and packed rotary geometry

- Added `engine/layout.py` with H3 video latent patchification and the official packed layout order: text, optional keyframe-condition rows, channel-major target audio, then target video.
- Ports the released rotary coordinate construction: float64 spatial grids normalized by latent area, 32-unit spatial scale, nonuniform temporal latent spacing (5/3 × 1,4,4,4,4), text-length time offset, and channel-major audio time/width placement.
- Emits exact packed modality indices/tags and conditioning video row count. T2VA/FL2VA audio conditioning rows remain zero, matching the upstream layout builder.
- This establishes structural input geometry; it does not yet bind the model's VAE latents, text encoder output, or top-level GGUF weights.


## Stage 112 — explicit compact/logical transformer block mapping

- Added `engine/block_mapping.py` to map compact GGUF storage indices onto the model's logical transformer positions.
- The mapping requires the checkpoint's exact `dropped_blocks` list and validates contiguous stored indices, unique/in-range dropped positions, and the retained count. It does not assume that GGUF block 0 is logical block 0 or invent the three omitted positions.
- This addresses the known 47 stored block namespaces versus 50 configured logical layers without silently misordering the transformer. The actual dropped-block metadata still must be read from the local checkpoint/config before constructing the runtime stack.


## Stage 113 — packed transformer forward orchestration

- Added `engine/forward.py` to connect modality projections, text refinement, packed sequence assembly, per-row two-time embeddings, 3-axis RoPE, streamed transformer blocks, final norm/output heads, and video/audio velocity extraction.
- Transformer blocks are executed through a callback one stored GGUF block at a time. The callback receives both compact storage index and resolved logical layer index, allowing block streaming without retaining the full 47-block runtime stack.
- The forward path requires the exact dropped-block list and refuses to run with an unresolved 47-to-50 mapping. It also validates the per-row timestep map and modality layout.
- This is the first cohesive transformer-forward orchestration layer. It still needs real GGUF top-level weight binding and a concrete streamed block callback before it can run against the checkpoint.


## Stage 114 — top-level GGUF weights and streamed block callback

- Added `runtime/h3_model_loader.py`: strict suffix-based resolution and shape/type validation for the current/endpoint timestep MLPs, video/audio/text input projections, final timestep-conditioned norm, and both output heads. Prefixes are tolerated, ambiguous/missing suffixes fail closed.
- Added `runtime/h3_streaming_runner.py`: constructs one `H3BlockRuntime`, executes it, and releases it before the next block. This is the concrete memory-bounded callback consumed by Stage 113's orchestrator.
- Block quantized tensors remain metadata/mmap-backed; shared BF16/F32 block parameters are loaded for the active block only. The top-level weights are loaded separately once.
- These modules have not yet been run against the local GGUF. Exact suffix and dtype compatibility must be confirmed by the first integrated checkpoint invocation; no generation or RAM improvement is claimed.


## Stage 115 — verified FL2VA pruning map

- Confirmed from the official HyperFlow H3 Flash model configuration/documentation that the FL2VA partition has 50 logical transformer layers with logical blocks 6, 21 and 22 dropped; the resulting GGUF stores 47 retained blocks.
- Added `FL2VA_DROPPED_BLOCKS = (6, 21, 22)` and made it the default mapping for the packed FL2VA forward. Explicit overrides remain possible for other partitions.
- The 47 compact GGUF indices map in order onto the 47 retained logical positions. This resolves the previous unknown mapping for this FL2VA checkpoint; it does not apply to the separate ref2va partition.


## Stage 116 — GGUF-native top-level names and token-refiner runtime

- Cross-checked the GGUF tensor namespace against the upstream stable-diffusion.cpp MiniMax-H3 loader. The actual names are `video_patch_proj`, `audio_patch_proj`, `condition_proj`, `time_embedder.proj_in/proj_out`, `endpoint_time_embedder.proj_in/proj_out`, and `final_layer.{norm,adaln_proj,video_out,audio_out}`.
- Corrected `runtime/h3_model_loader.py` to bind those GGUF-native names and logical shapes instead of Diffusers module aliases.
- Added `runtime/h3_token_refiner_runtime.py`, binding the two `token_refiner.blocks.*` layers, their fused QKV/MLP projections, norms and final norm to the existing GGUF projection dispatch and SDPA/Triton attention.
- The runtime now has concrete code for top-level model projections and the text refiner. Local tensor suffix/dtype verification remains pending the first invocation against the user's GGUF.


## Stage 117 — initial FL2VA latent creation

- Added `engine/latents.py` to draw the video latent tensor `[1,24,T,H,W]`, patchify it to 96-feature video rows, then draw channel-major stereo audio rows `[2*audio_latents,32]`.
- Draw order matches the upstream H3 pipeline: generated video noise first, generated audio noise second, both float32 and from the same optional generator.
- This supplies the initial generated streams for the packed forward/sampler loop. Conditioning-image noise and VAE-encoded reference rows are separate and not included in this T2VA baseline helper.


## Stage 118 — integrated FL2VA denoising loop

- Added `engine/generation.py` to run the two independent shifted sigma schedules, build per-row (t,r) plans, execute the packed transformer, and update video/audio rows until the terminal sigma.
- The loop creates one GGUF streaming block runner and one two-layer token-refiner runtime, then uses the Stage 113 forward path at each step. Conditioning rows are preserved by the sampler.
- Generated video rows are unpatchified to `[1,24,T,H,W]`; channel-major audio rows are reshaped to `[2,32,L]`, ready for the corresponding VAE decoders.
- The default Euler arithmetic is now the upstream MiniMax-H3 `blend` form. The optional stochastic re-noising path is supported with the same generator; it requires blend mode.
- This is a wired transformer denoising pipeline, but not yet runnable end-to-end: text encoder and VAE loading/decoding plus local GGUF binding must still be connected and verified.


## Stage 119 — Qwen3-VL-4B H3 text conditioning adapter

- Added `runtime/h3_text_conditioning.py` for the previously validated Qwen3-VL-4B block-24 path and `mmh3-4b-ClipProj-v3.1.safetensors`.
- ClipProj validates and loads `W [2560,5120]`, input/output calibration vectors and `sink_out [5120]`; it applies input normalization, the learned projection, output denormalization, then replaces token 0 with the learned sink vector.
- The adapter accepts the existing custom llama-cpp block-24 capture as a callback. It deliberately does not guess the custom Python binding's underlying context-pointer access.
- Known local model locations remain under `models/text_encoders/Qwen3VL-4B-Instruct-Q4_K_M.gguf` and `models/clip_projections/mmh3-4b-ClipProj-v3.1.safetensors`. The returned `[tokens,5120]` conditioning is ready for `denoise_h3_fl2va`.


## Stage 120 — standalone LightVAE-Lite INT8 ConvRot video decoder

- Added `runtime/h3_vae_int8.py` implementing the checkpoint's tensorwise W8A8 ConvRot linear: normalized regular Hadamard rotation (group 256), per-row activation quantization, per-output weight scales, int32 GEMM, and FP32 dequantization. Unsupported INT8 GEMM paths fall back to a per-layer dequantized linear.
- Extended the existing Triton online-softmax attention kernel to support 64D heads as well as the DiT's 128D heads.
- Added `runtime/h3_video_decoder.py`: standalone 36-layer ViT3D decoder, streamed one decoder block at a time from safetensors, spatial tile blending (256px tiles / 64px minimum overlap), and the H3 temporal chunk/overlap plan (17-frame chunks, three-frame drop).
- Decoder output is stitched on CPU to keep full-frame video buffers off the 4GB GPU. No ComfyUI imports are used. The runtime expects the selected `models/vae/minimax_h3_lightvae_lite_vae_int8_convrot.safetensors` checkpoint.
- This is an implementation, not yet locally executed. The first VAE invocation must verify checkpoint key/dtype compatibility, INT8 GEMM support/performance on SM75, and decoded frame count/quality.


## Stage 121 — standalone FP32 H3 audio VAE decoder

- Added `runtime/h3_audio_decoder.py` for the existing `models/vae/minimax_h3_audio_vae_fp32.safetensors`.
- Ports the decoder-only BigVGAN path: 32-channel latent denormalization, 1×1 latent-to-2048 projection, seven weight-normalized transposed-convolution stages, alias-free SnakeBeta activations, AMP residual blocks, and 32 kHz waveform output.
- The mono decoder processes the two stereo latent channels as separate batch items and returns `[1,2,samples]`. One audio latent represents 800 samples (40 latent tokens/sec at 32 kHz).
- Only decoder and input-projection parameters are loaded; encoder/posterior weights are not materialized. Parameters are streamed from safetensors into the FP32 runtime.
- Not yet locally executed; validate tensor-key coverage, exact output sample count, finite waveform and audible decode before claiming FL2VA audio success.


## Stage 122 — request geometry and local model configuration

- Added `engine/request.py` to align requested video frames to the VAE's exact `17*n+5` cadence, calculate video latent frames and 40 Hz audio latent count, then build the packed FL2VA layout and initial noise streams.
- For the default 512×288 canvas, latent geometry is derived from the 16× video VAE compression and H3's 2×2 transformer patching; no token/frame dimensions are hard-coded.
- Added `management/settings.py` with the current local transformer GGUF, Qwen3-VL-4B GGUF, ClipProj, LightVAE-Lite video VAE, FP32 audio VAE, output directory and hardware/runtime defaults.
- Added a minimal `requirements.txt`. The custom llama-cpp-python build with block-24 capture remains a separately installed dependency and is not replaced by a stock pip package.


## Stage 123 — end-to-end pipeline and MP4 muxing

- Added `engine/pipeline.py` to connect prompt conditioning, request geometry, GGUF top-level loading, streamed FL2VA denoising, then release the DiT before sequential video/audio VAE decoding.
- The pipeline accepts the user's existing Qwen block-24 text conditioner as a callback, so the custom llama-cpp capture stays isolated and is not replaced with a stock binding.
- Added `runtime/h3_media_writer.py` to stream RGB frames and stereo PCM through FFmpeg into H.264/AAC MP4. Audio is trimmed/padded to the exact video frame duration; only final media and a temporary WAV are written, never intermediate latents.
- This completes the intended code path from prompt callback to decoded video/audio tensors and MP4 muxer. It is still unverified on the local machine; first run must confirm GGUF names, VAE tensor inventories, INT8 GEMM, memory peaks and output quality.


## Stage 124 — mixed-precision correctness, custom schedules and cancellation

- Corrected packed sequence assembly to preserve the official float64 fractional RoPE coordinates; they are cast to float32 only when building the DiT RoPE tables.
- Aligned FP32 video/audio patch projection outputs to the text-refiner BF16 stream before packed scatter, matching the upstream mixed-precision forward contract.
- Preserved BF16/FP16 activation dtype through both DiT and ViT3D RoPE, preventing accidental promotion of the full transformer stream to FP32.
- Corrected token-refiner GGUF bindings to the native `token_refiner.blocks.*.attn.qkv_proj/out_proj` and `mlp.fc1/fc2` names, including split Q/K/V fallback.
- Added custom non-increasing sigma-sequence support to the full denoising loop while retaining canonical 4/6/8 grids and rejecting non-positive step counts.
- Added cancellation checks between DiT blocks, video VAE layers/temporal chunks, and audio VAE stages, with progress callbacks for denoising, video layers and audio resblocks.
- Added strict final decoded frame-count and audio sample-count checks against the request geometry.


## Stage 125 — cancellation/progress and bounded media streaming

- Added `should_abort` checks between DiT blocks, video VAE transformer layers and temporal chunks, and BigVGAN audio resblocks/stages.
- Added progress callbacks for denoising steps, video VAE layers and audio channel/stage/resblock positions.
- MP4 muxing now converts and writes one video frame at a time instead of allocating a second full-video RGB copy in host RAM.
- The pipeline validates exact decoded video frames and audio latent-hop sample counts before returning the result.


## Stage 126 — first/last keyframe FL2VA path

- Added a dedicated metadata-driven LightVAE-Lite keyframe encoder using `lightvae-lite-h3-encoder.safetensors`, separate from the INT8 ConvRot video decoder checkpoint.
- The encoder reads the checkpoint's `architecture` metadata and `kept_residual_indices`, reconstructs full/pruned residual blocks, loads strictly, and streams FP16 modules to CUDA one at a time. Default tile geometry is 128 px with 64 px overlap for the 4 GB GPU.
- First-frame input is resized to the target canvas; last-frame input is cover-resized and center-cropped. The encoder returns normalized 24-channel single-frame latents. Posterior mean is the default (matching the existing H3 video-VAE keyframe path); posterior sampling remains configurable.
- Added first/last condition rows to packed video input, condition-noise augmentation at 0.999, and matching pinned (t,r) rows. Generated video latents remain separate for final decoding.
- Added native Qwen block-24 capture through the custom `llama_get_layer_output` binding and automatic ClipProj application when no custom text conditioner is supplied. Qwen text conditioning remains independent of the LightVAE image-conditioning stream.
- The new keyframe encoder and complete pipeline wiring are implementation-only at this point. They have not been run against the local encoder checkpoint or through a complete FL2VA generation; no end-to-end success is claimed.


## Stage 127 — end-to-end progress and abort hooks

- Added pipeline stage callbacks for Qwen conditioning, keyframe encoding, transformer loading, denoising, video decoding, audio decoding and completion.
- Added per-transformer-block progress during streamed DiT execution (step, stored block, logical block), in addition to per-step callbacks.
- Added cancellable MP4 frame streaming with per-frame progress. An aborted/failed mux removes the partial output and temporary WAV.
- These hooks let the UI remain responsive during long stages without writing intermediate latent/debug files.


## Stage 128 — one-call MP4 entry point

- Added `generate_h3_fl2va_to_file`: runs the standalone FL2VA pipeline, then streams video frames and audio into the final MP4 without requiring callers to manually connect the writer.
- Exposes per-frame mux progress and passes the same abort callback through generation and muxing. Lower-level tensor-returning `generate_h3_fl2va` remains available.


## Stage 129 — first end-to-end smoke test: SM75 BF16 JIT blocker

- User ran `test.py` at 512×288, 22 frames, one smoke-test step. Qwen conditioning and transformer loading completed; execution entered denoising and failed during Triton GEMM JIT compilation.
- PTX assembler rejected `.bf16` and `cvt.f32.bf16` because these instructions require SM80+, while the target GTX 1650 is SM75.
- This is a kernel input-dtype compatibility issue, not evidence of incorrect checkpoint weights or failed Qwen conditioning.
- Fixed `runtime/h3_triton_gemm.py` to convert activation rows to FP32 before passing them to the Q4_K/Q6_K Triton kernels. The kernels accumulate in FP32; results are still cast back to the original activation dtype.
- The read-only NumPy GGUF warning is informational: the mapped tensor payload is only read by the kernel and is not mutated.
- Awaiting rerun of the same 22-frame/one-step `test.py`. No end-to-end generation pass is claimed.


## Stage 130 — remaining SM75 BF16 JIT source identified and patched

- The rerun after Stage 129 still failed during denoising with PTX `.bf16 requires sm_80+`. The GEMM input conversion alone did not resolve it.
- Inspection identified the remaining source: `runtime/h3_triton_attention.py` passed BF16 Q/K/V pointers and allocated a BF16 output pointer to the Triton kernel. Its FP32 reductions did not prevent BF16 memory/conversion instructions from being emitted.
- Updated the attention boundary to convert Q/K/V to contiguous FP32 before launch, allocate FP32 output, and cast the returned tensor to the original dtype in PyTorch. Thus the Triton kernel itself receives only FP32 pointers on SM75.
- This is a targeted compatibility fix, not yet locally validated. Awaiting the same 22-frame/one-step smoke test rerun.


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


## Stage 134 — SwiGLU ordering correction (checkpoint verification outstanding)

- A shared h3_swiglu helper was introduced in the transformer and token refiner, with [gate, value] ordering, based on the separate LowVRAM-MiniMax-H3 implementation.
- Important qualification: that repository uses a different GGUF. Its FC1 half ordering is not proof of HyperFlow H3's ordering. The HyperFlow-specific ordering has not yet been independently verified against its own checkpoint/conversion source; do not treat this change as confirmed until that check is complete.
- Added tests/test_swiglu_order.py to test the helper's declared operation. This unit test does not establish that the declared ordering matches HyperFlow H3.
- The user reports the one-step run now produces a non-noise image/video, but the visual quality and this SwiGLU assumption remain unverified.

## Stage 135 — correct LightVAE-Lite video RoPE axes

- User reports the HyperFlow video decode has visible spatial tile boundaries, while the VAE decode in LowVRAM-MiniMax-H3 is smooth.
- Compared the decoder implementations. The working repository's CPU-streamed decoder explicitly mirrors ViTDecoder.forward and selects the decoder's final two axes, (height, width), for video RoPE. Its code comment warns that including the singleton temporal axis corrupts rotary positions and creates visibly tiled/repeated output.
- HyperFlow runtime/h3_video_decoder.py instead generated RoPE IDs for (time, height, width), used three rotary axes, and appended three-dimensional register-token IDs. This is a concrete decoder-geometry mismatch for the same LightVAE-Lite video decoder contract.
- Changed HyperFlow's VAE tile preparation to use only 2D spatial coordinates (height, width), two-axis RoPE tables, and two-dimensional suffix IDs. Kept HyperFlow's own INT8 ConvRot weights, temporal chunking, tile geometry, and decoder implementation; no VAE code was copied wholesale.
- Pushed as commit 5afd11c. Source-level correction only: the user's next decode must confirm whether tile boundaries are gone. Do not claim visual success until that test is reported.

## Stage 136 — Flask demo application completed

- Completed `demo_app.py` as a local standalone Flask interface for prompt, frame count, width/height, inference schedule, seed, attention backend, update mode, stochastic sampling, working-set trim cadence, optional first/last image conditioning, and MP4 filename.
- Added the missing Flask runtime dependency to `requirements.txt`.
- Default test configuration is the user's requested prompt, 512×288, 39 frames, and one diagnostic denoising interval `(1.0, 0.0)`. The UI also offers the official 4/6/8-step schedules; those use their canonical grids.
- Includes live elapsed time in HH:MM:SS, continuous transformer-block progress, stage messages, cancellation, and an in-page MP4 player. Outputs are saved under the repository's `videos/` folder.
- This is an application/code integration update only. The Flask UI has not been run on the user's machine; the 512×288, 39-frame generation test remains pending.


## Stage 137 — live transformer ETA

- Added a live ETA beside elapsed time in the Flask render monitor. The estimate starts with the first completed transformer block, so model/text-conditioning startup time does not distort the initial rate.
- ETA is recalculated from completed transformer blocks and elapsed denoising time on each status refresh. It is hidden once transformer progress completes, while later decode/mux stages continue.
- Source/UI change pushed; local browser validation is pending.

## Stage 138 — read-only transformer block layout focus diagnostic

- Added `debug/104_block_layout_focus.py` to inspect the actual HyperFlow GGUF projection layouts for stored blocks 8–22, with all-block layout groups for comparison.
- Reports dense/factorized modes, quantization types, low-rank ranks and packed projection MiB. Uses GGUF metadata/read-only mapped tensor sizes only; it does not dequantize weights, allocate CUDA tensors, instantiate transformer blocks, or alter generation/runtime code.
- This is intentionally separate from an active generation run. Run it after the current generation finishes; its result will show whether the consistently faster middle blocks have smaller/factorized projection workloads.
- No sampler, transformer, VAE, text encoder, or running-generation code was changed.


## Confirmed generation baseline — 2026-12-13

- User-confirmed 4-step generation at 512×288 completed with good video quality.
- Transformer denoising completed all 188/188 block executions (4 × 47 retained blocks) in 2,257.5 seconds (37m 37.5s).
- Video decoding began at 2,257.7 seconds; audio decoding began at 2,302.6 seconds. The reported run is the quality baseline for the Krea-inspired runtime work.
- Preserve the current sampler/transformer behavior. Optimize weight staging, projection transfer and reader/block lifetimes on `feature/krea-low-vram-runtime`; do not change model math as part of the memory-management port.
- Avoid repeating completed quantization/parity tests. Use the existing validated Q4_K/Q6_K Triton GEMM results and this generation as baselines; require focused validation after implementation.


## Krea-runtime port — implementation update (2026-12-13)

- Code inspection corrected the initial gap assessment: `engine/pipeline.py` already opens one `GGUFReader`, builds one tensor map, and keeps both alive for the complete `denoise_h3_fl2va()` call across all denoising steps. The reader is released only after denoising. Do not duplicate or redesign this lifecycle.
- The actual major gap was `runtime/h3_triton_gemm.py`: it previously made a contiguous host copy of the entire packed projection and transferred the entire payload to CUDA for every linear call.
- Branch `feature/krea-low-vram-runtime` now changes `triton_linear()` to stage 128 output rows at a time from the mapped GGUF tensor, transfer only that tile, and write each tile's result into the CUDA-resident output. Q4_K and Q6_K decode math is unchanged; factorized projections continue to use their existing two-call path.
- Implementation commit: `cf757449e1de751401bd94bc58f2fba00e2c802d`.
- This is a code change, not yet a validated performance or correctness result. Focused Q4_K/Q6_K projection parity validation is required before a full generation comparison. Preserve the successful 4-step 512×288 output as the baseline; do not alter sampler or transformer math.

- Added one focused validation script, `debug/105_tiled_triton_gemm_parity.py`, which checks representative Q4_K factorized-down and Q6_K dense projections against GGUF reference dequantization using the new 128-row path. It emits compact JSON and checks numerical parity; run it once before a full generation comparison. Commit: `cfdefc26f65f2364ee49e05c79cb72e4da4c331e`.


### Krea runtime implementation — persistent block metadata (2026-12-13)

- The complete `debug/` directory was removed from the Krea runtime branch. New focused validation belongs in `test/`; do not recreate `debug/` or add standalone tiling experiments.
- Inspection found the GGUF reader and tensor map already live across the full denoising call. The missing lifecycle piece was that `H3BlockDispatch` metadata was rebuilt every time a transformer block ran, including on every denoising step.
- The streaming runner now lazily creates and retains one metadata-only `H3BlockDispatch` per stored block for the lifetime of the runner. These dispatches hold references to mmap-backed GGUF tensors; they do not decode projection matrices or move weights to CUDA.
- `H3BlockRuntime` now accepts the cached dispatch while still creating active-block auxiliary tensors on CUDA for execution and releasing the runtime after the block. No all-block CUDA weight cache was introduced.
- Commits: `7be4626` (runtime accepts cached dispatch), `115c3f4` (runner caches dispatch metadata).
- This removes repeated dispatch reconstruction across steps. It is an architectural improvement, not yet a measured speedup. Preserve the sampler and current good-quality output. Next inspect and improve active-block auxiliary host staging/lifetime and projection transfer within the full runtime; do not send the user another tiling test.


### Krea runtime implementation — persistent host auxiliary cache (2026-12-13)

- Found repeated per-step overhead in `H3BlockRuntime`: each block execution recopied its six small BF16/F32 shared auxiliary tensors from the mmap-backed GGUF into fresh NumPy/PyTorch host allocations, then transferred them to CUDA.
- Each cached `H3BlockDispatch` now owns a host-side auxiliary tensor cache. The first execution decodes/copies each auxiliary once; subsequent denoising steps reuse that CPU tensor and transfer only the current block's auxiliary weights to CUDA.
- CUDA copies remain scoped to the active `H3BlockRuntime` and are released with it. No projection matrix is added to this cache; large projection weights remain mmap-backed and use the existing bounded transfer path.
- Expected trade-off: retain a modest amount of decoded host auxiliary memory across the generation to avoid repeated host allocations/conversions. No speedup is claimed until measured.
- Commits: `1e2686d` (per-dispatch host cache), `739e624` (runtime reuse).
- No new diagnostic or tiling test was added. Next inspect the end-to-end activation device path and projection staging overhead; preserve the validated sampler and video output.


### Krea runtime implementation — reusable projection staging allocation (2026-12-13)

- `runtime/h3_triton_gemm.py` now allocates one bounded CUDA scratch buffer per quantized linear invocation, sized for at most one configured output-row tile.
- Each mmap-backed CPU tile is copied into that same scratch buffer and consumed by the existing Q4_K/Q6_K Triton kernel. Tile copies and kernel launches use the current CUDA stream, preserving ordering before the scratch buffer is reused; each invocation owns its own buffer, so concurrent calls do not share scratch memory.
- This removes repeated per-tile CUDA allocation/free churn. It does not cache full projection matrices, alter tile size, change quantization math, or modify sampler/transformer behavior.
- Commit: `e41bec0d4d53897a69ae8d88c083bf7a016f215a`.
- Local CUDA validation and a full-generation timing comparison are pending. No speedup or parity result is claimed until the existing hardware workflow confirms it.


### Krea runtime implementation — denoising activation lifetime and sampler storage reuse (2026-12-13)

- Found a cross-step VRAM lifetime issue in `engine/generation.py`: the previous `H3TransformerOutput` `forward` object remained referenced while the next transformer pass was being computed. It includes packed hidden activations and both modality velocity tensors. The loop now explicitly releases it immediately after the sampler update, before beginning the next step.
- `update_generated_modalities()` now supports an opt-in in-place mode. The generation loop uses it because the prior latent state is dead after each update. This avoids cloning the full video and audio latent-row tensors on every denoising step; conditioning rows remain untouched. The default remains non-mutating for other callers.
- These changes do not alter sampler equations, sigma schedules, transformer math, or generated-row selection. They target avoidable peak memory and allocation overhead between denoising steps.
- Commits: `d6bc590` (sampler storage reuse), `44aa8b0` (release previous step activations).
- Hardware timing and quality comparison are pending; no performance or output-equivalence claim is made until the existing 512×288 generation baseline is rerun.

### Krea runtime implementation — rolling block ETA and loader compatibility fix (2026-12-13)

- `demo_app.py` now estimates remaining transformer time from a rolling average of the most recent eight completed block intervals, rather than an overall average from the start of denoising. The ETA adapts as block execution rates change and uses the existing global `completed/total` progress count.
- Fixed an integration issue introduced by the host auxiliary cache: `_aux_tensor()` now accepts an optional cache. Transformer blocks pass their persistent per-dispatch cache; the token refiner, which materializes its small auxiliary weights once for its own lifetime, uses the no-cache form. This prevents the token-refiner constructor from failing due to the new required argument.
- The denoising loop now releases prior-step packed activations before the next forward and uses in-place updates only for the dead previous latent state. The public sampler default remains non-mutating.
- Commits: `a13f219` (rolling ETA), `2cc8c33` (token-refiner compatibility), `d6bc590` and `44aa8b0` (sampler/activation lifetime).
- Static code inspection completed; local Windows/CUDA generation remains required to validate runtime behavior and measure end-to-end impact.

### Krea runtime implementation — avoid per-projection FP32 activation/output copies (2026-12-13)

- `runtime/h3_triton_gemm.py` now keeps projection input activations in their existing dtype (normally BF16) and casts loaded values to FP32 inside the Triton kernel for accumulation. Previously every quantized projection created a full FP32 CUDA copy of its input activation.
- The Triton kernels still accumulate dot products in FP32, but now store directly into an output tensor with the activation dtype. This is numerically equivalent to the prior FP32 output followed by a dtype cast, while avoiding a second full-size output allocation and conversion.
- Q4_K/Q6_K weight decoding, accumulation order, tile geometry, and sampler/transformer math are unchanged. These changes reduce avoidable activation memory traffic across every quantized projection.
- Commits: `06c40eb` (native-dtype activation input), `7237b13` (native-dtype output storage).
- Hardware validation and the 512×288 generation comparison are pending; no speedup or parity result is claimed yet.

- Compatibility safeguard added after reviewing the target GPU: native BF16 projection buffers are used only on CUDA capability 8.0+; SM75/Turing (the GTX 1650 target) retains the original FP32 activation and output staging path. This avoids relying on unsupported native BF16 conversion on the target architecture. Commit: `de1321d`.


### Stage 137 — visible transformer block-start progress
- Root cause of the apparent stall: progress was emitted only after a transformer block returned. A slow first block therefore left `test.py` and the Studio monitor showing no block activity while the block was still executing.
- Added an explicit block-start callback through the pipeline and denoising loop. `test.py` now emits `block_start` immediately before each block executes, then retains the existing completed-block event after the block returns.
- Studio now displays the active global block (`running N/total`) separately from completed blocks, so progress does not falsely count an unfinished block as complete. The existing 47 retained blocks per step and total-execution counter remain unchanged.
- No model math, quantization, tiling, sampler, or inference schedule changed. Hardware timing remains unverified until rerun on the GTX 1650.

- Added root `app.py` as a compatibility launcher so `python app.py` starts the same updated Studio implementation in `demo_app.py`.


### Performance correction — revert unvalidated projection tiling (2026-12-13)

- Reverted `runtime/h3_triton_gemm.py` to the pre-Krea-branch implementation from baseline `e8307755137c1dd112e4059afb787c25ae7b165e`.
- The 128-row implementation launched a separate Triton kernel for every output-row tile, while each kernel iterated across the full quantized input width. This multiplied launch overhead per projection and had no measured speedup on the GTX 1650.
- Restored one full packed-projection transfer and one Triton launch per projection, matching the previously working implementation. This intentionally trades VRAM use for avoiding the unvalidated launch overhead; the user's 4GB device must validate memory headroom.
- Kept transformer math, sampler, schedules, progress callbacks, and the confirmed 512×288 quality baseline unchanged. No tiling tests requested or added.


### Performance correction — cache timestep-independent text refinement (2026-12-13)

- Found a second major avoidable cost in `engine/generation.py`: `run_h3_packed_transformer()` called `project_modality_inputs(..., refine_text=...)` on every denoising step, so both quantized H3 token-refiner blocks were executed repeatedly on identical timestep-independent text context.
- Added a generation-lifetime cache around the token-refiner callback. The first forward computes the refined context; subsequent denoising steps reuse the exact tensor. The context projection remains in its existing location, and video/audio projections, transformer math, schedules and sampler are unchanged.
- This follows the Krea conditioning structure, where text fusion/refinement is completed once before the DiT denoising stack. Hardware speedup is not yet measured; the user's next generation is the validation.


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

- Kept forced `EmptyWorkingSet()` trimming disabled: it can evict the mmap-backed GGUF pages at arbitrary block boundaries and trigger expensive rereads.
- Added a Windows process-memory-priority scope around transformer denoising. It temporarily lowers the process memory priority to LOW so Windows can reclaim its resident pages earlier when system RAM is under pressure, without forcibly emptying the working set at fixed intervals. The previous priority is restored afterward; unsupported APIs/platforms fall back safely.
- This is a pressure hint, not a hard RAM cap or a guarantee against paging. Hardware validation is required to determine whether it prevents system-wide memory pressure without materially slowing generation.
