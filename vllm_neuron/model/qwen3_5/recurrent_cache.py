# SPDX-License-Identifier: Apache-2.0
"""Shared Qwen3.8 recurrent cache compile regions."""

from __future__ import annotations

import logging
from collections.abc import Mapping, Sequence

import torch
from torch import nn

from vllm_neuron.functional.recurrent_state import (
    read_mamba_state_pages_grouped,
    write_mamba_state_pages_grouped,
)
from vllm_neuron.model.kv_cache import MambaStateViewLayout

from .config import FULL_ATTENTION, LINEAR_ATTENTION

_QWEN3_8_27B_LAYER_TYPES = tuple(
    FULL_ATTENTION if (layer_idx + 1) % 4 == 0 else LINEAR_ATTENTION
    for layer_idx in range(64)
)


def _validate_num_layers(num_layers: int) -> None:
    if num_layers <= 0:
        raise ValueError(
            f"The recurrent cache group has {num_layers} layers. "
            "Set num_layers to a positive value."
        )


def _validate_block_tables(tables: Sequence[torch.Tensor]) -> None:
    for index, table in enumerate(tables):
        if table.dtype not in (torch.int32, torch.int64):
            raise ValueError(
                f"Recurrent block table {index} has dtype {table.dtype}. "
                "Use an integer tensor."
            )


class _Qwen3_5RecurrentGroupReader(nn.Module):
    """Read a fixed number of GDN layers from one physical cache pool.

    The input order is the carrier, all block tables, and all cold-state masks.
    """

    def __init__(self, layout: MambaStateViewLayout, num_layers: int) -> None:
        super().__init__()
        _validate_num_layers(num_layers)
        self.layout = layout
        self.num_layers = num_layers

    def forward(
        self,
        state_base: torch.Tensor,
        *tables_and_cold_masks: torch.Tensor,
    ) -> tuple[torch.Tensor, ...]:
        expected = 2 * self.num_layers
        actual = len(tables_and_cold_masks)
        if actual != expected:
            raise ValueError(
                f"The recurrent reader received {actual} cache arguments, "
                f"but it needs {expected}. Pass {self.num_layers} block tables "
                f"first, then pass {self.num_layers} cold-state masks."
            )
        tables = tables_and_cold_masks[: self.num_layers]
        cold_masks = tables_and_cold_masks[self.num_layers :]
        _validate_block_tables(tables)
        for index, cold_mask in enumerate(cold_masks):
            if cold_mask.dtype is not torch.bool:
                raise ValueError(
                    f"Recurrent cold-state mask {index} has dtype "
                    f"{cold_mask.dtype}. Use a Boolean tensor."
                )
        pages = read_mamba_state_pages_grouped(
            (state_base,),
            tuple(
                (self.layout, table, cold_mask)
                for table, cold_mask in zip(tables, cold_masks, strict=True)
            ),
        )
        return tuple(state for layer_pages in pages for state in layer_pages)


class _Qwen3_5RecurrentGroupUnpacker(nn.Module):
    """Convert cache states to contiguous GDN module axes."""

    def __init__(self, num_layers: int) -> None:
        super().__init__()
        _validate_num_layers(num_layers)
        self.num_layers = num_layers

    def forward(
        self,
        *states: torch.Tensor,
    ) -> tuple[torch.Tensor, ...]:
        expected = 2 * self.num_layers
        actual = len(states)
        if actual != expected:
            raise ValueError(
                f"The recurrent unpacker received {actual} state tensors, "
                f"but it needs {expected}. Pass one convolution state and one "
                f"recurrent state for each of the {self.num_layers} layers."
            )
        return tuple(
            output
            for index in range(0, expected, 2)
            for output in (
                states[index].transpose(1, 2).contiguous(),
                states[index + 1].transpose(-1, -2).contiguous(),
            )
        )


class _Qwen3_5RecurrentGroupWriter(nn.Module):
    """Write a fixed number of GDN layers to one physical cache pool.

    The input order is all state pairs, the carrier, and all block tables.
    """

    def __init__(self, layout: MambaStateViewLayout, num_layers: int) -> None:
        super().__init__()
        _validate_num_layers(num_layers)
        self.layout = layout
        self.num_layers = num_layers

    def forward(
        self,
        *states_base_and_tables: torch.Tensor,
    ) -> torch.Tensor:
        expected = 3 * self.num_layers + 1
        actual = len(states_base_and_tables)
        if actual != expected:
            raise ValueError(
                f"The recurrent writer received {actual} arguments, "
                f"but it needs {expected}. Pass {2 * self.num_layers} state "
                f"tensors, the carrier, and {self.num_layers} block tables."
            )

        state_count = 2 * self.num_layers
        # Dynamo orders graph inputs by the first tensor operation. The state
        # operations and table checks place a three-layer carrier at input 9.
        # This permutation does not change the tensor computation.
        states = tuple(
            state.contiguous() for state in states_base_and_tables[:state_count]
        )
        raw_tables = states_base_and_tables[state_count + 1 :]
        _validate_block_tables(raw_tables)
        tables = (raw_tables[0].contiguous(), *raw_tables[1:])
        state_base = states_base_and_tables[state_count]

        def pack_conv(state: torch.Tensor) -> torch.Tensor:
            if state.ndim == 3:
                return state.transpose(1, 2).contiguous()
            if state.ndim == 4:
                return state.permute(0, 1, 3, 2).contiguous()
            raise ValueError(
                f"The GDN convolution state has {state.ndim} dimensions. "
                "Use a state with three or four dimensions."
            )

        write_mamba_state_pages_grouped(
            (state_base,),
            tuple(
                (
                    self.layout,
                    tables[index],
                    # The grouped write accepts a state with or without the
                    # checkpoint axis when the table has one column.
                    (
                        pack_conv(states[2 * index]),
                        states[2 * index + 1].transpose(-1, -2).contiguous(),
                    ),
                )
                for index in range(self.num_layers)
            ),
        )
        # A normal output keeps the mutating graph executable. A mutation-only
        # child graph has no storage-backed output.
        return states[0].clone()


@torch.compiler.disable
def _call_compiled_recurrent_group(
    module: nn.Module,
    *args: torch.Tensor,
):
    """Call an already compiled recurrent region outside the parent graph."""
    return module(*args)


@torch.compiler.disable
def _drain_compiled_marker(marker: torch.Tensor) -> None:
    """Wait for queued child graphs when the marker has real data."""
    if marker.device.type == "meta":
        return
    marker.reshape(-1)[:1].cpu()


def _log_recurrent_pool_layout(
    logger: logging.Logger,
    group_layers: Mapping[int, tuple[int, ...]],
    layer_types: Sequence[str],
) -> None:
    """Log each recurrent pool size and warn for an unexpected 27B layout."""
    pool_sizes = tuple(
        (group, len(group_layers[group])) for group in sorted(group_layers)
    )
    logger.info("Layer counts in recurrent cache pools: %s.", pool_sizes)
    if tuple(layer_types) == _QWEN3_8_27B_LAYER_TYPES and any(
        size != 3 for _group, size in pool_sizes
    ):
        logger.warning(
            "The Qwen3.8-27B recurrent cache pool sizes are %s. "
            "The expected layout has three layers in each pool. "
            "Check the cache pool assignment to prevent extra child graphs.",
            pool_sizes,
        )
