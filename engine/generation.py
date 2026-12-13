"""Complete FL2VA two-schedule denoising loop around the standalone transformer."""
from __future__ import annotations

from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass

import torch

from engine.forward import H3TransformerOutput, run_h3_packed_transformer
from engine.layout import H3PackedLayout, unpatchify_video_latents
from engine.sampler import update_generated_modalities
from engine.schedule import (
    AUDIO_SHIFT,
    DEFAULT_STEPS,
    VIDEO_SHIFT,
    build_row_time_pairs,
    shift_sigmas,
    sigma_grid,
)
from engine.time_embedding import HyperFlowTimeWeights
from engine.transformer_io import InputProjectionWeights, OutputProjectionWeights
from runtime.h3_streaming_runner import H3StreamingBlockRunner
from runtime.h3_token_refiner_runtime import H3TokenRefinerRuntime


@dataclass(frozen=True)
class H3DenoiseResult:
    video_latents: torch.Tensor       # [1,24,T,H,W]
    audio_latents: torch.Tensor       # [2,32,L]
    video_rows: torch.Tensor
    audio_rows: torch.Tensor


def _move_layout(layout: H3PackedLayout, device: torch.device) -> H3PackedLayout:
    return H3PackedLayout(
        layout.position_ids.to(device),
        layout.token_tags.to(device),
        layout.video_indices.to(device=device, dtype=torch.long),
        layout.audio_indices.to(device=device, dtype=torch.long),
        layout.text_indices.to(device=device, dtype=torch.long),
        layout.num_condition_video_rows,
        layout.num_condition_audio_rows,
    )


@torch.no_grad()
def denoise_h3_fl2va(
    *,
    video_patches: torch.Tensor,
    audio_rows: torch.Tensor,
    text_condition: torch.Tensor,
    layout: H3PackedLayout,
    time_weights: HyperFlowTimeWeights,
    input_weights: InputProjectionWeights,
    output_weights: OutputProjectionWeights,
    gguf_tensors: dict,
    num_latent_frames: int,
    latent_height: int,
    latent_width: int,
    num_audio_latents: int,
    num_inference_steps: int = DEFAULT_STEPS,
    sigma_sequence: Sequence[float] | torch.Tensor | None = None,
    stored_block_indices: Iterable[int] = range(47),
    dropped_blocks: Iterable[int] = (6, 21, 22),
    attention_backend: str = "triton",
    update_form: str = "blend",
    stochastic_sampling: bool = False,
    generator: torch.Generator | None = None,
    condition_video_timestep: float = 0.999,
    audio_channels: int = 2,
    video_channels: int = 24,
    audio_latent_channels: int = 32,
    on_step: Callable[[int, int], None] | None = None,
    on_transformer_block: Callable[[int, int, int], None] | None = None,
    on_transformer_block_start: Callable[[int, int, int], None] | None = None,
    should_abort: Callable[[], bool] | None = None,
) -> H3DenoiseResult:
    """Run the real packed FL2VA transformer and separate video/audio schedules.

    The caller supplies encoded Qwen text context, loaded top-level weights,
    initial latent rows and a GGUF reader tensor map. Each transformer block is
    instantiated and released individually by H3StreamingBlockRunner.
    """
    if num_inference_steps <= 0:
        raise ValueError("num_inference_steps must be positive")
    device = video_patches.device
    if audio_rows.device != device or text_condition.device != device:
        raise ValueError("video, audio and text tensors must share a device")
    if video_patches.ndim != 2 or video_patches.shape[1] != video_channels * 4:
        raise ValueError("video_patches must be [video_rows,96] for the H3 (1,2,2) patch")
    if audio_rows.ndim != 2 or audio_rows.shape[1] != audio_latent_channels:
        raise ValueError("audio_rows must be [audio_rows,32]")
    layout = _move_layout(layout, device)
    if layout.video_indices.numel() != video_patches.shape[0]:
        raise ValueError("layout video row count does not match video_patches")
    if layout.audio_indices.numel() != audio_rows.shape[0]:
        raise ValueError("layout audio row count does not match audio_rows")
    if layout.text_indices.numel() != text_condition.shape[0]:
        raise ValueError("layout text row count does not match text_condition")

    # Normalize both canonical tuple grids and custom sequences to the same
    # tensor representation before validation and denoising.
    raw_grid = torch.as_tensor(
        sigma_grid(num_inference_steps) if sigma_sequence is None else sigma_sequence,
        dtype=torch.float32,
    ).flatten()
    if raw_grid.numel() < 2:
        raise ValueError("custom sigma_sequence must contain at least two values")
    if bool((raw_grid[1:] > raw_grid[:-1]).any()):
        raise ValueError("sigma_sequence must be non-increasing")
    video_sigmas = shift_sigmas(raw_grid, VIDEO_SHIFT)
    audio_sigmas = shift_sigmas(raw_grid, AUDIO_SHIFT)
    video_times = 1.0 - video_sigmas
    audio_times = 1.0 - audio_sigmas
    from management import settings

    runner = H3StreamingBlockRunner(
        gguf_tensors,
        device=device,
        attention_backend=attention_backend,
        trim_block_interval=settings.WORKING_SET_TRIM_BLOCK_INTERVAL,
        trim_enabled=settings.WORKING_SET_TRIM_ENABLED,
    )
    text_refiner = H3TokenRefinerRuntime(
        gguf_tensors, device=device, attention_backend=attention_backend
    )
    # Text context and the token refiner are timestep-independent. The packed
    # forward previously reran both refiner blocks before every DiT pass. Cache
    # the first refined result and reuse it for subsequent denoising steps.
    refined_text_cache: torch.Tensor | None = None

    def refine_text_once(text_hidden: torch.Tensor) -> torch.Tensor:
        nonlocal refined_text_cache
        if refined_text_cache is None:
            refined_text_cache = text_refiner(text_hidden)
        return refined_text_cache
    stored = tuple(int(i) for i in stored_block_indices)
    dropped = tuple(int(i) for i in dropped_blocks)

    def guarded_block_runner(stored_index: int, logical_index: int, block_inputs):
        if should_abort is not None and should_abort():
            raise InterruptedError("H3 FL2VA generation cancelled")
        if on_transformer_block_start is not None:
            on_transformer_block_start(step + 1, stored_index, logical_index)
        output = runner(stored_index, logical_index, block_inputs)
        if on_transformer_block is not None:
            on_transformer_block(step + 1, stored_index, logical_index)
        return output

    for step in range(len(raw_grid) - 1):
        if should_abort is not None and should_abort():
            raise InterruptedError("H3 FL2VA generation cancelled")
        t, r, row_indices = build_row_time_pairs(
            video_indices=layout.video_indices,
            audio_indices=layout.audio_indices,
            num_condition_video_rows=layout.num_condition_video_rows,
            num_condition_audio_rows=layout.num_condition_audio_rows,
            num_text_tokens=layout.text_indices.numel(),
            video_time=(float(video_times[step]), float(1.0 - video_sigmas[step + 1])),
            audio_time=(float(audio_times[step]), float(1.0 - audio_sigmas[step + 1])),
            condition_video_timestep=max(float(video_times[step]), condition_video_timestep),
        )
        forward: H3TransformerOutput = run_h3_packed_transformer(
            video_patches=video_patches,
            audio_latents=audio_rows,
            text_condition=text_condition,
            layout=layout,
            timestep=t,
            endpoint_timestep=r,
            timestep_indices=row_indices,
            time_weights=time_weights,
            input_weights=input_weights,
            output_weights=output_weights,
            block_runner=guarded_block_runner,
            text_refiner=refine_text_once,
            stored_block_indices=stored,
            dropped_blocks=dropped,
            logical_block_count=50,
        )
        video_patches, audio_rows = update_generated_modalities(
            video_patches,
            audio_rows,
            forward.video_velocity,
            forward.audio_velocity,
            video_sigma=video_sigmas[step],
            video_sigma_next=video_sigmas[step + 1],
            audio_sigma=audio_sigmas[step],
            audio_sigma_next=audio_sigmas[step + 1],
            video_timestep=video_times[step],
            audio_timestep=audio_times[step],
            num_condition_video_rows=layout.num_condition_video_rows,
            num_condition_audio_rows=layout.num_condition_audio_rows,
            update_form=update_form,
            stochastic_sampling=stochastic_sampling,
            video_generator=generator,
            audio_generator=generator,
            inplace=True,
        )
        # The previous packed hidden state and velocity tensors are no longer
        # needed once both modality updates have completed. Drop them before
        # starting the next transformer pass to avoid overlapping two steps'
        # full packed activations in VRAM.
        del forward
        if on_step is not None:
            on_step(step + 1, len(raw_grid) - 1)

    generated_video = video_patches[layout.num_condition_video_rows:]
    generated_audio = audio_rows[layout.num_condition_audio_rows:]
    video_latents = unpatchify_video_latents(
        generated_video,
        num_latent_frames=num_latent_frames,
        latent_height=latent_height,
        latent_width=latent_width,
        channels=video_channels,
        patch_size=(1, 2, 2),
    )
    expected_audio_rows = num_audio_latents * audio_channels
    if generated_audio.shape[0] != expected_audio_rows:
        raise ValueError(
            f"expected {expected_audio_rows} generated audio rows, got {generated_audio.shape[0]}"
        )
    audio_latents = generated_audio.reshape(
        audio_channels, num_audio_latents, audio_latent_channels
    ).permute(0, 2, 1).contiguous()
    return H3DenoiseResult(video_latents, audio_latents, video_patches, audio_rows)
