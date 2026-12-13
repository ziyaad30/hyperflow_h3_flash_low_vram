# MiniMax-H3 HyperFlow FL2VA — Low VRAM

Standalone MiniMax-H3 HyperFlow Flash FL2VA generation for a 4 GB CUDA GPU. The runtime uses the local Q4_K_M transformer GGUF, the custom Qwen3-VL-4B block-24 conditioning path, the LightVAE-Lite INT8 ConvRot video decoder, and the FP32 BigVGAN audio decoder.

## Current implementation

- Standalone 47-block GGUF DiT execution with Q4_K/Q6_K Triton projections and online-softmax attention.
- Verified FL2VA logical layout: 50 logical layers with dropped blocks 6, 21 and 22.
- Two-time timestep embeddings, packed video/text/audio rows, 3-axis RoPE and separate video/audio sigma schedules.
- Two-layer text token refiner and streamed one-block-at-a-time DiT execution.
- Video patchification, H3 frame alignment (17n+5), 40 Hz audio latent geometry and independent Euler updates.
- Qwen3-VL-4B block-24 to 5120D ClipProj adapter.
- Standalone tiled/temporal-chunked LightVAE-Lite ViT3D video decoder with INT8 ConvRot linears.
- Standalone FP32 H3 BigVGAN audio decoder and FFmpeg MP4 muxer.

## Local paths

Edit `management/settings.py` if the model files are stored elsewhere. Current defaults:

- Transformer: `models/diffusion_models/minimax_h3_fl2va_hyperflow_flash_14b-Q4_K_M.gguf`
- Text encoder: `models/text_encoders/Qwen3VL-4B-Instruct-Q4_K_M.gguf`
- ClipProj: `models/clip_projections/mmh3-4b-ClipProj-v3.1.safetensors`
- Video decoder VAE: `models/vae/minimax_h3_lightvae_lite_vae_int8_convrot.safetensors`
- Dedicated keyframe encoder: `models/vae/lightvae-lite-h3-encoder.safetensors`
- Audio VAE: `models/vae/minimax_h3_audio_vae_fp32.safetensors`

The custom llama-cpp-python build exposing block-24 hidden-state capture is intentionally external. The runtime accepts it through the text-conditioner callback and does not overwrite it with a stock package. First/last images use the separate metadata-bearing LightVAE-Lite encoder checkpoint; Qwen text conditioning remains text-only by default.

## Python entry point

The existing Qwen capture callback is wrapped by the ClipProj adapter, then passed into the generation pipeline:

```python
from management import settings
from runtime.h3_text_conditioning import H3ClipProjection, H3TextConditioner
from engine.pipeline import generate_h3_fl2va
from runtime.h3_media_writer import write_h3_mp4

projection = H3ClipProjection(settings.CLIP_PROJECTION, device=settings.DEVICE)
text_conditioner = H3TextConditioner(capture_block24, projection)

result = generate_h3_fl2va(
    prompt="A cinematic scene with natural environmental audio",
    text_conditioner=text_conditioner,
    num_frames=73,
    width=512,
    height=288,
    num_inference_steps=6,
    seed=1234,
)

# Optional FL2VA keyframes (first frame is stretched; last frame is center-cropped):
# result = generate_h3_fl2va(..., image=first_frame, last_image=last_frame)

write_h3_mp4(
    result.video,
    result.audio,
    settings.OUTPUT_ROOT / "h3_fl2va.mp4",
    fps=result.geometry.fps,
    sample_rate=result.sample_rate,
)
```

`capture_block24` is the project's existing custom llama-cpp Qwen3-VL-4B capture function. It must return the hidden state from block 24 with shape `[tokens,2560]` or `[1,tokens,2560]`.

Frame counts are rounded up to the VAE's exact 17n+5 temporal cadence. The 512×288 default canvas is a multiple of 32. The pipeline does not impose a fixed maximum inference-step count; canonical upstream sigma grids are available for 4, 6 and 8 steps, while custom sigma sequences are supported by the schedule API.

## Verification status

The architecture and generation components are now wired, but the complete local checkpoint path has **not yet been run end-to-end**. The first integrated run must confirm local GGUF tensor suffixes/dtypes, token-refiner projection inventory, VAE safetensors key coverage, SM75 INT8 GEMM behavior, host/GPU memory peaks, decoded frame/sample counts and output quality. No generation pass is claimed until that run succeeds.

No ComfyUI, Diffusers or HyperFlow runtime imports are used in the production engine.
