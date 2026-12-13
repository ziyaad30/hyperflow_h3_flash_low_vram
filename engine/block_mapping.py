"""Explicit mapping from compact GGUF block storage to the logical H3 stack."""
from __future__ import annotations

from collections.abc import Iterable, Mapping
from typing import TypeVar

T = TypeVar("T")

# Official fl2va partition pruning: logical blocks 6, 21 and 22 are identities.
FL2VA_DROPPED_BLOCKS = (6, 21, 22)


def resolve_stored_to_logical(
    stored_indices: Iterable[int],
    *,
    logical_block_count: int,
    dropped_blocks: Iterable[int],
) -> dict[int, int]:
    """Map compact stored indices to logical positions using the checkpoint's dropped-block list.

    The GGUF block namespaces are compact storage indices. Logical positions
    are not inferred from their names: the exact dropped-block list is required.
    """
    stored = sorted(int(i) for i in stored_indices)
    dropped_values = [int(i) for i in dropped_blocks]
    dropped = sorted(set(dropped_values))
    if logical_block_count <= 0:
        raise ValueError("logical_block_count must be positive")
    if len(dropped) != len(dropped_values):
        raise ValueError("dropped_blocks contains duplicates")
    if any(i < 0 or i >= logical_block_count for i in dropped):
        raise ValueError("dropped block index outside logical stack")
    retained = [i for i in range(logical_block_count) if i not in set(dropped)]
    if stored != list(range(len(stored))):
        raise ValueError("stored GGUF indices must be contiguous and zero-based")
    if len(stored) != len(retained):
        raise ValueError(
            f"stored block count {len(stored)} does not match retained logical count {len(retained)}"
        )
    return {storage_index: logical_index for storage_index, logical_index in zip(stored, retained)}


def remap_stored_blocks(
    stored_blocks: Mapping[int, T],
    *,
    logical_block_count: int,
    dropped_blocks: Iterable[int],
) -> dict[int, T]:
    """Return blocks keyed by logical index, rejecting incomplete or ambiguous mappings."""
    mapping = resolve_stored_to_logical(
        stored_blocks.keys(),
        logical_block_count=logical_block_count,
        dropped_blocks=dropped_blocks,
    )
    return {mapping[stored_index]: block for stored_index, block in stored_blocks.items()}
