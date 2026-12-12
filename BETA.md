# Beta Status

## Current stage
**Stage 1 — FL2VA GGUF checkpoint forensics**

Repository initialized. No model code has been written yet. The user is downloading the FL2VA Q4_K_M GGUF separately.

## Completed
- [x] New repository created.
- [x] Project scope and constraints documented in `NOTES.md`.
- [x] Local environment diagnostic run by user: Python 3.12.12, PyTorch 2.9.0+cu126, Triton 3.2.0, CUDA 12.6, GTX 1650 SM75 / 4 GB VRAM.
- [ ] GGUF file available locally and inspected.

## Completed environment test
`debug/00_environment_check.py` passed on the user's machine. The environment is confirmed; no package changes are currently required.

## Current test (after GGUF download)
Run:

```powershell
python debug/01_gguf_inspect.py
```

If the file is outside the expected repository paths, pass its full path:

```powershell
python debug/01_gguf_inspect.py "D:\\path\\to\\minimax_h3_fl2va_hyperflow_flash_14b-Q4_K_M.gguf"
```

This is a read-only inventory: metadata, tensor count, quantization types, layer indices, factorised/endpoint tensor names and focused projection samples. It does not load weights onto the GPU or write files.

## Next steps (gated by test results)
1. [x] Review environment diagnostic output.
2. [x] Add `debug/01_gguf_inspect.py`.
3. [ ] Inspect actual tensor names, dimensions, quantization types and file integrity when the download completes.
4. [ ] Build isolated CPU/GPU tests for GGUF tensor decoding and Q4_K/Q6_K matrix operations.
5. [ ] Progressively implement and test transformer blocks, conditioning, VAEs and generation.

## Test log
- 2026-12-13: Initial repository documentation and environment diagnostic added.
- 2026-12-13: User environment diagnostic passed: Python 3.12.12, PyTorch 2.9.0+cu126, Triton 3.2.0, GTX 1650 4 GB / SM75.
- 2026-12-13: Added read-only Stage 1 GGUF inspection script. Awaiting model download and local run.
