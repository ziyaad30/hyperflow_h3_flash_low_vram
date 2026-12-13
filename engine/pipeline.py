"""Complete standalone H3 FL2VA generation orchestration."""
from __future__ import annotations

import gc
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import torch
from gguf import GGUFReader

from engine.generation import denoise_h3_fl2va
from engine.request import (
    H3RequestGeometry,
    prepare_h3_fl2va_request,
    prepare_h3_keyframes,
    h3_request_geometry,
)
from runtime.h3_audio_decoder import H3AudioVAEDecoder
from runtime.h3_model_loader import load_h3_top_level_weights
from runtime.h3_text_conditioning import H3ClipProjection, H3TextConditioner, H3TextConditioning
from runtime.h3_qwen_capture import H3QwenBlock24Capture
from runtime.h3_video_decoder import H3LightVAELiteVideoDecoder
from runtime.h3_video_decoder_minimax import H3MiniMaxStyleVideoDecoder
from runtime.h3_video_encoder import H3LightVAELiteVideoEncoder
from runtime.h3_media_writer import write_h3_mp4
from runtime.h3_working_set import prefer_low_process_memory_priority
from management import settings


@dataclass(frozen=True)
class H3GenerationResult:
    geometry: H3RequestGeometry
    video: torch.Tensor
    audio: torch.Tensor
    sample_rate: int


TextConditioner = Callable[..., object]


def _require_file(path: Path, label: str) -> None:
    if not path.is_file():
        raise FileNotFoundError(f"{label} not found: {path}")


def _release_cuda() -> None:
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


@torch.no_grad()
def generate_h3_fl2va(
    *,
    prompt: str,
    text_conditioner: TextConditioner | None = None,
    num_frames: int,
    image=None,
    last_image=None,
    width: int = settings.DEFAULT_WIDTH,
    height: int = settings.DEFAULT_HEIGHT,
    num_inference_steps: int = settings.DEFAULT_INFERENCE_STEPS,
    sigma_sequence: tuple[float, ...] | None = None,
    seed: int = 0,
    device: str | torch.device = settings.DEVICE,
    attention_backend: str = settings.ATTENTION_BACKEND,
    stochastic_sampling: bool = False,
    update_form: str = "blend",
    on_stage: Callable[[str], None] | None = None,
    on_denoise_step: Callable[[int, int], None] | None = None,
    on_transformer_block: Callable[[int, int, int], None] | None = None,
    on_transformer_block_start: Callable[[int, int, int], None] | None = None,
    on_video_encoder_progress: Callable[[int, int, int], None] | None = None,
    on_video_layer: Callable[[int], None] | None = None,
    on_audio_progress: Callable[[int, int, int], None] | None = None,
    should_abort: Callable[[], bool] | None = None,
    video_decoder_backend: str = "hyperflow",
) -> H3GenerationResult:
    """Generate H3 FL2VA from text, optional first/last keyframes, and audio.

    First/last images are encoded independently by the dedicated LightVAE-Lite
    encoder. Qwen block-24 conditioning remains text-only by default; an
    optional vision-aware callback may add image tokens if required.
    """
    if not isinstance(prompt, str) or not prompt.strip():
        raise ValueError("prompt must be a non-empty string")
    device = torch.device(device)
    for path, label in (
        (settings.TRANSFORMER_GGUF, "transformer GGUF"),
        (settings.VIDEO_VAE, "video VAE"),
        (settings.AUDIO_VAE, "audio VAE"),
    ):
        _require_file(path, label)

    def report_stage(name: str) -> None:
        if should_abort is not None and should_abort():
            _release_cuda()
            raise InterruptedError("H3 FL2VA generation cancelled")
        if on_stage is not None:
            on_stage(name)

    h3_request_geometry(num_frames=num_frames, width=width, height=height)
    keyframes, keyframe_anchors = prepare_h3_keyframes(
        image=image, last_image=last_image, width=width, height=height
    )
    if keyframes:
        _require_file(settings.VIDEO_ENCODER_VAE, "LightVAE-Lite keyframe encoder")

    report_stage("qwen_conditioning")
    if text_conditioner is None:
        _require_file(settings.TEXT_ENCODER_GGUF, "Qwen3-VL text encoder GGUF")
        _require_file(settings.CLIP_PROJECTION, "Qwen/H3 ClipProj")
        capture = H3QwenBlock24Capture(
            settings.TEXT_ENCODER_GGUF,
            context=settings.QWEN_CONTEXT,
            batch=settings.QWEN_BATCH,
            gpu_layers=settings.QWEN_GPU_LAYERS,
            add_bos=settings.QWEN_ADD_BOS,
        )
        projection = H3ClipProjection(settings.CLIP_PROJECTION, device=device)
        text_conditioner = H3TextConditioner(capture, projection)
    if not callable(text_conditioner):
        raise TypeError("text_conditioner must be callable")
    if isinstance(text_conditioner, H3TextConditioner):
        captured = text_conditioner.encode(
            prompt, keyframes=keyframes, keyframe_anchors=keyframe_anchors
        )
    else:
        captured = text_conditioner(prompt)
    del text_conditioner

    if isinstance(captured, H3TextConditioning):
        text_condition, text_token_tags = captured.embeddings, captured.token_tags
    elif isinstance(captured, tuple) and len(captured) == 2:
        text_condition, text_token_tags = captured
    else:
        text_condition = captured
        if text_condition.ndim == 3:
            token_count = text_condition.shape[1]
        elif text_condition.ndim == 2:
            token_count = text_condition.shape[0]
        else:
            raise ValueError("text conditioner must return rank-2/3 embeddings")
        text_token_tags = torch.ones(token_count, dtype=torch.long)

    if text_condition.ndim == 3:
        if text_condition.shape[0] != 1:
            raise ValueError("text conditioning batch size must be one")
        text_condition = text_condition[0]
    if text_condition.ndim != 2 or text_condition.shape[-1] != 5120:
        raise ValueError("text conditioner must return [tokens,5120] H3 conditioning")
    text_token_tags = torch.as_tensor(text_token_tags, dtype=torch.long).flatten()
    if text_token_tags.shape != (text_condition.shape[0],):
        raise ValueError("text token tags must match the projected conditioning length")
    if not torch.isfinite(text_condition).all():
        raise FloatingPointError("text conditioner returned non-finite values")
    text_condition = text_condition.to(device=device, dtype=torch.float32)
    del captured
    _release_cuda()

    condition_latents = []
    if keyframes:
        report_stage("keyframe_encoding")
        encoder = H3LightVAELiteVideoEncoder(
            settings.VIDEO_ENCODER_VAE,
            device=device,
            tile_size=settings.VIDEO_ENCODER_TILE_SIZE,
            tile_overlap=settings.VIDEO_ENCODER_TILE_OVERLAP,
            posterior_mode=settings.KEYFRAME_POSTERIOR_MODE,
            encode_seed=settings.KEYFRAME_ENCODE_SEED,
        )
        try:
            for keyframe in keyframes:
                condition_latents.append(
                    encoder.encode_condition(
                        keyframe,
                        on_progress=on_video_encoder_progress,
                        should_abort=should_abort,
                    )
                )
        finally:
            encoder.close()
            del encoder
            _release_cuda()

    generator = torch.Generator(device="cpu")
    generator.manual_seed(int(seed))
    prepared = prepare_h3_fl2va_request(
        text_token_tags=text_token_tags,
        condition_latents=tuple(condition_latents),
        keyframe_anchors=keyframe_anchors,
        keyframe_noise_aug=settings.KEYFRAME_NOISE_AUG,
        num_frames=num_frames,
        width=width,
        height=height,
        generator=generator,
        device=device,
    )

    report_stage("transformer_loading")
    reader = GGUFReader(str(settings.TRANSFORMER_GGUF), mode="r")
    tensor_map = {str(t.name): t for t in reader.tensors}
    top_weights = load_h3_top_level_weights(tensor_map, device=device)
    geometry = prepared.geometry
    try:
        report_stage("denoising")
        # Give Windows permission to reclaim this process's resident pages
        # earlier under system-wide RAM pressure. Unlike EmptyWorkingSet(), this
        # does not flush the mmap-backed GGUF working set at fixed block intervals.
        with prefer_low_process_memory_priority():
            denoised = denoise_h3_fl2va(
                video_patches=prepared.latents.video_patches,
                audio_rows=prepared.latents.audio_rows,
                text_condition=text_condition,
                layout=prepared.layout,
                time_weights=top_weights.time,
                input_weights=top_weights.inputs,
                output_weights=top_weights.outputs,
                gguf_tensors=tensor_map,
                num_latent_frames=geometry.latent_frames,
                latent_height=geometry.latent_height,
                latent_width=geometry.latent_width,
                num_audio_latents=geometry.audio_latents,
                num_inference_steps=num_inference_steps,
                sigma_sequence=sigma_sequence,
                condition_video_timestep=settings.KEYFRAME_NOISE_AUG,
                attention_backend=attention_backend,
                update_form=update_form,
                stochastic_sampling=stochastic_sampling,
                generator=generator,
                on_step=on_denoise_step,
                on_transformer_block=on_transformer_block,
                on_transformer_block_start=on_transformer_block_start,
                should_abort=should_abort,
            )
    finally:
        del top_weights, tensor_map, reader, text_condition, text_token_tags, prepared
        _release_cuda()
    video_latents = denoised.video_latents
    audio_latents = denoised.audio_latents
    del denoised

    decoder_types = {
        "hyperflow": H3LightVAELiteVideoDecoder,
        "minimax": H3MiniMaxStyleVideoDecoder,
    }
    if video_decoder_backend not in decoder_types:
        raise ValueError("video_decoder_backend must be 'hyperflow' or 'minimax'")
    decoder_type = decoder_types[video_decoder_backend]
    report_stage(f"video_decoding_{video_decoder_backend}")
    video_decoder = decoder_type(
        settings.VIDEO_VAE,
        device=device,
        tile_size=settings.VIDEO_TILE_SIZE,
        tile_overlap_min=settings.VIDEO_TILE_OVERLAP,
    )
    try:
        video = video_decoder.decode(
            video_latents, on_layer=on_video_layer, should_abort=should_abort
        )
    finally:
        del video_decoder
        _release_cuda()
    if not torch.isfinite(video).all():
        raise FloatingPointError("video VAE returned non-finite frames")
    if video.shape[2] != geometry.aligned_frames:
        raise RuntimeError(
            f"video VAE decoded {video.shape[2]} frames; expected {geometry.aligned_frames}"
        )
    del video_latents
    _release_cuda()

    report_stage("audio_decoding")
    audio_decoder = H3AudioVAEDecoder(settings.AUDIO_VAE, device=device)
    try:
        audio = audio_decoder.decode(
            audio_latents, on_progress=on_audio_progress, should_abort=should_abort
        )
    finally:
        del audio_decoder
        _release_cuda()
    if not torch.isfinite(audio).all():
        raise FloatingPointError("audio VAE returned non-finite samples")
    expected_samples = geometry.audio_latents * 800
    if audio.shape[-1] != expected_samples:
        raise RuntimeError(
            f"audio VAE decoded {audio.shape[-1]} samples; expected {expected_samples}"
        )
    del audio_latents
    _release_cuda()

    report_stage("complete")
    return H3GenerationResult(
        geometry=geometry,
        video=video,
        audio=audio,
        sample_rate=32000,
    )



def generate_h3_fl2va_to_file(
    *,
    output_path: str | Path = settings.OUTPUT_ROOT / "h3_fl2va.mp4",
    on_mux_frame: Callable[[int, int], None] | None = None,
    **generation_kwargs,
) -> H3GenerationResult:
    """Run FL2VA and stream the final video/audio directly into an MP4."""
    result = generate_h3_fl2va(**generation_kwargs)
    write_h3_mp4(
        result.video,
        result.audio,
        output_path,
        fps=result.geometry.fps,
        sample_rate=result.sample_rate,
        on_frame=on_mux_frame,
        should_abort=generation_kwargs.get("should_abort"),
    )
    return result
