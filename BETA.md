# Beta Status

## Current stage
**Stage 0 — Repository and local runtime verification**

Repository initialized. No model code has been written yet. The user is downloading the FL2VA Q4_K_M GGUF separately.

## Completed
- [x] New repository created.
- [x] Project scope and constraints documented in `NOTES.md`.
- [ ] Local environment diagnostic run by user.
- [ ] GGUF file available locally and inspected.

## Current test
Run:

```powershell
python debug/00_environment_check.py
```

The script does not need the GGUF or model companion files. It reports Python, OS, PyTorch/CUDA, GPU, Triton and optional package availability in compact JSON.

## Next steps (gated by test results)
1. Review environment diagnostic output.
2. Add a GGUF metadata/tensor inventory script once the checkpoint is downloaded.
3. Inspect actual tensor names, dimensions, quantization types and file integrity.
4. Build isolated CPU/GPU tests for GGUF tensor decoding and Q4_K/Q6_K matrix operations.
5. Progressively implement and test transformer blocks, conditioning, VAEs and generation.

## Test log
- 2026-12-13: Initial repository documentation and environment diagnostic added. Awaiting user run.
