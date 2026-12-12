# MiniMax-H3 HyperFlow FL2VA Low-VRAM — Project Notes

## Goal
Build a standalone, low-VRAM implementation of the actual HyperFlow H3 Flash **FL2VA 13.7B** model, using its `fl2va_gguf/minimax_h3_fl2va_hyperflow_flash_14b-Q4_K_M.gguf` checkpoint. Independently implement the loader, transformer, quantized execution and generation pipeline.

## Workflow
- Work one testable step at a time.
- Put reproducible diagnostic scripts in `debug/`.
- User pulls and runs each test locally; implementation decisions follow actual output.
- Update `NOTES.md` and `BETA.md` as discoveries and test results arrive.
- Never claim a local test passed unless the user ran it and supplied the result.

## Target hardware / environment
- NVIDIA GeForce GTX 1650, 4 GB VRAM (Turing, SM75).
- Windows, 16 GB system RAM.
- Python environment: `wan_312_triton32`; Python 3.12; PyTorch 2.9.0+cu126; Triton 3.2.0.
- Validate the actual runtime with debug scripts; do not assume every dependency is present.

## Model facts to verify against the downloaded checkpoint
- Target is FL2VA, not REF2VA.
- GGUF: Q4_K_M overall label with selective tensor types (including Q6_K and BF16/F32 tensors); inspect actual tensor types, never assume uniform quantization.
- Reported FL2VA structure: 47 retained transformer blocks, hidden size 5376, 42 heads, head dimension 128.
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
