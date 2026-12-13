# MiniMax-H3 HyperFlow FL2VA — Low VRAM

Standalone MiniMax-H3 HyperFlow Flash FL2VA generation for a 4 GB CUDA GPU. The runtime uses the local Q4_K_M transformer GGUF, the custom Qwen3-VL-4B block-24 conditioning path, the LightVAE-Lite INT8 ConvRot video decoder, and the FP32 BigVGAN audio decoder.

## Current implementation

- Standalone 47-block GGUF DiT execution with Q4_K/Q6_K Triton projections and online-softmax attention.
- Verified FL2VA logical layout: 50 logical layers with dropped blocks 6, 21 and 22.
- Two-time timestep embeddings, packed video/text/audio rows, 3-axis RoPE and separate video/audio sigma schedules.
- Two-layer text token refiner and streamed one-block-at-a-time DiT execution.
- Video patchification, H3 frame alignment (17n+5), 40 Hz audio latent geometry and independent Euler updates.
- Qwen3-VL-4B block-24 to 5120D ClipProj adapter.
- Standalone metadata-driven LightVAE-Lite first/last keyframe encoder with streamed FP16 residual/downsample modules.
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

The default pipeline uses the custom llama-cpp `llama_get_layer_output` binding for Qwen3-VL block-24 capture, then applies the ClipProj adapter. A custom `text_conditioner` can still be supplied when needed.

```python
from management import settings
from engine.pipeline import generate_h3_fl2va
from runtime.h3_media_writer import write_h3_mp4

result = generate_h3_fl2va(
    prompt="A cinematic scene with natural environmental audio",
    num_frames=73,
    width=512,
    height=288,
    num_inference_steps=6,
    seed=1234,
    image=first_frame,       # optional first keyframe
    last_image=last_frame,   # optional last keyframe
)

write_h3_mp4(
    result.video,
    result.audio,
    settings.OUTPUT_ROOT / "h3_fl2va.mp4",
    fps=result.geometry.fps,
    sample_rate=result.sample_rate,
)
```

The Qwen capture requires the custom llama-cpp-python build exposing `llama_get_layer_output`; the pipeline checks for it when capturing. The separate LightVAE-Lite encoder checkpoint handles optional first/last images (first frame stretched, last frame center-cropped). Its posterior-mean path is the default; `management/settings.py` can select posterior sampling instead.


## Verification status

The architecture and generation components are now wired, but the complete local checkpoint path has **not yet been run end-to-end**. The first integrated run must confirm local GGUF tensor suffixes/dtypes, token-refiner projection inventory, VAE safetensors key coverage, SM75 INT8 GEMM behavior, host/GPU memory peaks, decoded frame/sample counts and output quality. No generation pass is claimed until that run succeeds.

No ComfyUI, Diffusers or HyperFlow runtime imports are used in the production engine.


For a single-call generation-and-save workflow, use `generate_h3_fl2va_to_file(output_path=..., prompt=..., num_frames=...)`. It streams MP4 frames and supports `on_mux_frame` progress plus the same `should_abort` callback used by generation.


Progress hooks are available as `on_stage(stage)`, `on_transformer_block(step, stored_block, logical_block)`, `on_denoise_step(step, total_steps)`, `on_video_encoder_progress(tile, stage, residual)`, `on_video_layer(layer)`, `on_audio_progress(channel, stage, block)`, and `on_mux_frame(frame, total_frames)`. Pass one `should_abort()` callback to cancel between work units and remove incomplete MP4 output.
