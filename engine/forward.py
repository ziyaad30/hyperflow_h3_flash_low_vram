"""End-to-end packed MiniMax-H3 transformer forward orchestration.

The GGUF block callback is invoked one stored block at a time, allowing the
runtime to stream block weights instead of retaining the complete stack.
"""
from __future__ import annotations

from collections.abc import Callable, Iterable
from dataclasses import dataclass

import torch

from engine.block_mapping import FL2VA_DROPPED_BLOCKS, resolve_stored_to_logical
from engine.layout import H3PackedLayout
from engine.packed_sequence import assemble_packed_sequence, split_packed_outputs
from engine.time_embedding import HyperFlowTimeWeights, hyperflow_time_embedding
from engine.transformer_block import BlockInputs
from engine.transformer_io import (
    InputProjectionWeights,
    OutputProjectionWeights,
    final_norm_and_output_heads,
    project_modality_inputs,
)


@dataclass(frozen=True)
class H3TransformerOutput:
    video_velocity: torch.Tensor
    audio_velocity: torch.Tensor
    packed_hidden: torch.Tensor


BlockRunner = Callable[[int, int, BlockInputs], torch.Tensor]
TextRefiner = Callable[[torch.Tensor], torch.Tensor]


def _rope_tables(
    position_ids: torch.Tensor,
    *,
    rope_freq_dim: int = 16,
    theta: float = 10000.0,
) -> tuple[torch.Tensor, torch.Tensor]:
    if position_ids.ndim != 2 or position_ids.shape[1] != 3:
        raise ValueError("position_ids must be [sequence,3]")
    pos = position_ids.to(torch.float32)
    inv = 1.0 / (
        theta ** (
            torch.arange(0, 2 * rope_freq_dim, 2, device=pos.device, dtype=torch.float32)
            / (2 * rope_freq_dim)
        )
    )
    freq = torch.cat(tuple(pos[:, axis:axis + 1] * inv for axis in range(3)), dim=-1)
    freq = torch.cat((freq, freq), dim=-1)
    return freq.cos(), freq.sin()


def run_h3_packed_transformer(
    *,
    video_patches: torch.Tensor,
    audio_latents: torch.Tensor,
    text_condition: torch.Tensor,
    layout: H3PackedLayout,
    timestep: torch.Tensor,
    endpoint_timestep: torch.Tensor,
    timestep_indices: torch.Tensor,
    time_weights: HyperFlowTimeWeights,
    input_weights: InputProjectionWeights,
    output_weights: OutputProjectionWeights,
    block_runner: BlockRunner,
    stored_block_indices: Iterable[int],
    dropped_blocks: Iterable[int] = FL2VA_DROPPED_BLOCKS,
    logical_block_count: int = 50,
    text_refiner: TextRefiner | None = None,
    hyperflow_gate: float = 0.25,
) -> H3TransformerOutput:
    """Run projections, packed forward, streamed blocks and both output heads.

    The block_runner callback receives (stored_index, logical_index, BlockInputs)
    and must execute exactly one real GGUF block. It can create and release the
    block runtime inside the callback to keep host/GPU memory bounded.
    """
    device = video_patches.device
    layout_tensors = (
        audio_latents, text_condition, layout.position_ids, layout.token_tags,
        layout.video_indices, layout.audio_indices, layout.text_indices,
    )
    if any(x.device != device for x in layout_tensors):
        raise ValueError("all modality inputs and packed layout tensors must share a device")

    video_rows, audio_rows, text_rows = project_modality_inputs(
        video_patches, audio_latents, text_condition, input_weights, refine_text=text_refiner
    )
    packed = assemble_packed_sequence(
        video_rows=video_rows,
        text_rows=text_rows,
        audio_rows=audio_rows,
        video_indices=layout.video_indices,
        text_indices=layout.text_indices,
        audio_indices=layout.audio_indices,
        video_positions=layout.position_ids.index_select(0, layout.video_indices),
        text_positions=layout.position_ids.index_select(0, layout.text_indices),
        audio_positions=layout.position_ids.index_select(0, layout.audio_indices),
    )
    if not torch.equal(packed.token_tags, layout.token_tags):
        raise ValueError("layout token tags disagree with the packed modality indices")

    t = timestep.to(device=device, dtype=torch.float32).flatten()
    r = endpoint_timestep.to(device=device, dtype=torch.float32).flatten()
    row_indices = timestep_indices.to(device=device, dtype=torch.long).flatten()
    if row_indices.shape != (layout.sequence_length,):
        raise ValueError("timestep_indices must contain one entry per packed sequence row")
    if row_indices.numel() and (int(row_indices.min()) < 0 or int(row_indices.max()) >= t.numel()):
        raise ValueError("timestep_indices outside distinct timestep-pair table")
    temb = hyperflow_time_embedding(t, r, time_weights, gate=hyperflow_gate)
    adaln_indices = row_indices * 3 + packed.token_tags
    rope_cos, rope_sin = _rope_tables(packed.position_ids)

    mapping = resolve_stored_to_logical(
        stored_block_indices,
        logical_block_count=logical_block_count,
        dropped_blocks=dropped_blocks,
    )
    hidden = packed.hidden
    for stored_index in sorted(mapping):
        logical_index = mapping[stored_index]
        block_inputs = BlockInputs(hidden, temb, adaln_indices, rope_cos, rope_sin)
        updated = block_runner(stored_index, logical_index, block_inputs)
        if updated.shape != hidden.shape:
            raise ValueError(
                f"stored block {stored_index}/logical {logical_index} returned {tuple(updated.shape)}, "
                f"expected {tuple(hidden.shape)}"
            )
        hidden = updated

    video_head, audio_head = final_norm_and_output_heads(
        hidden, temb, row_indices, output_weights
    )
    video_velocity, audio_velocity = split_packed_outputs(
        video_head, audio_head, layout.video_indices, layout.audio_indices
    )
    return H3TransformerOutput(video_velocity, audio_velocity, hidden)
