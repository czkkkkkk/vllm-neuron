# SPDX-License-Identifier: Apache-2.0
"""Exercise BF16 recurrent cache regions against real vLLM 0.32 page layouts."""

import pytest
import torch
from vllm.v1.kv_cache_interface import MambaAttentionBackendEnum, MambaSpec

from vllm_neuron.functional.recurrent_state import prepare_mamba_state_cache_access
from vllm_neuron.model.kv_cache import carve_mamba_state_views
from vllm_neuron.model.qwen3_5.recurrent_cache import (
    _Qwen3_5RecurrentGroupReader,
    _Qwen3_5RecurrentGroupUnpacker,
    _Qwen3_5RecurrentGroupWriter,
)

STATE_SHAPES = ((3, 8), (2, 3, 4))
STATE_DTYPES = (torch.bfloat16, torch.float32)


def _page_size() -> int:
    return sum(
        torch.empty(shape, dtype=dtype).numel()
        * torch.empty((), dtype=dtype).element_size()
        for shape, dtype in zip(STATE_SHAPES, STATE_DTYPES, strict=True)
    )


def _state_pool(num_pages: int):
    page_size = _page_size()
    spec = MambaSpec(
        block_size=1,
        shapes=STATE_SHAPES,
        dtypes=STATE_DTYPES,
        page_size_padded=page_size,
        mamba_type=MambaAttentionBackendEnum.GDN_ATTN,
        mamba_cache_mode="none",
        num_heads=1,
        tokens_per_state=-1,
        tp_replicated=False,
    )
    raw = torch.zeros(num_pages * page_size, dtype=torch.int8)
    views = carve_mamba_state_views(raw, spec)
    bases, layout = prepare_mamba_state_cache_access(views)
    return views, bases, layout


@pytest.mark.parametrize("num_layers", [1, 2, 3])
def test_recurrent_group_helpers_preserve_layer_and_page_order(num_layers):
    """The helpers read and write one, two, or three layers in page order."""
    (conv_pages, recurrent_pages), bases, layout = _state_pool(num_layers + 1)
    tables = tuple(
        torch.tensor([[page]], dtype=torch.int32) for page in range(1, num_layers + 1)
    )
    cold_masks = tuple(torch.tensor([False]) for _ in range(num_layers))
    expected_states = []
    for layer_idx, page in enumerate(range(1, num_layers + 1)):
        conv_page = torch.arange(24, dtype=torch.bfloat16).view(3, 8)
        conv_page = conv_page + 100 * layer_idx
        recurrent_page = torch.arange(24, dtype=torch.float32).view(2, 3, 4)
        recurrent_page = recurrent_page + 100 * layer_idx
        conv_pages[page].copy_(conv_page)
        recurrent_pages[page].copy_(recurrent_page)
        expected_states.extend(
            (
                conv_page.transpose(0, 1).unsqueeze(0),
                recurrent_page.transpose(-1, -2).unsqueeze(0),
            )
        )

    reader = _Qwen3_5RecurrentGroupReader(layout, num_layers)
    unpacker = _Qwen3_5RecurrentGroupUnpacker(num_layers)
    writer = _Qwen3_5RecurrentGroupWriter(layout, num_layers)
    actual_states = unpacker(*reader(bases[0], *tables, *cold_masks))

    assert len(actual_states) == 2 * num_layers
    for actual, expected in zip(actual_states, expected_states, strict=True):
        torch.testing.assert_close(actual, expected)

    updated_states = tuple(state + 1000 for state in expected_states)
    marker = writer(*updated_states, bases[0], *tables)

    torch.testing.assert_close(marker, updated_states[0])
    for layer_idx, page in enumerate(range(1, num_layers + 1)):
        torch.testing.assert_close(
            conv_pages[page],
            updated_states[2 * layer_idx][0].transpose(0, 1),
        )
        torch.testing.assert_close(
            recurrent_pages[page],
            updated_states[2 * layer_idx + 1][0].transpose(-1, -2),
        )


@pytest.mark.parametrize("num_layers", [1, 2, 3])
def test_recurrent_group_helpers_compile_each_supported_layer_count(num_layers):
    """Dynamo compiles each supported recurrent child graph signature."""
    (_conv_pages, _recurrent_pages), bases, layout = _state_pool(2 * num_layers + 1)
    tables = tuple(
        torch.tensor([[page]], dtype=torch.int32) for page in range(1, num_layers + 1)
    )
    cold_masks = tuple(torch.tensor([False]) for _ in range(num_layers))
    reader = torch.compile(
        _Qwen3_5RecurrentGroupReader(layout, num_layers),
        backend="eager",
        fullgraph=True,
    )
    unpacker = torch.compile(
        _Qwen3_5RecurrentGroupUnpacker(num_layers),
        backend="eager",
        fullgraph=True,
    )
    writer = torch.compile(
        _Qwen3_5RecurrentGroupWriter(layout, num_layers),
        backend="eager",
        fullgraph=True,
    )

    states = unpacker(*reader(bases[0], *tables, *cold_masks))
    updates = tuple(
        torch.full_like(state, index + 1) for index, state in enumerate(states)
    )
    write_tables = tuple(
        torch.tensor([[page]], dtype=torch.int32)
        for page in range(num_layers + 1, 2 * num_layers + 1)
    )

    marker = writer(*updates, bases[0], *write_tables)

    torch.testing.assert_close(marker, updates[0])


@pytest.mark.parametrize("checkpoint_count", [1, 3])
def test_compiled_writer_places_each_checkpoint_on_its_selected_page(
    checkpoint_count,
):
    """The compiled writer maps each checkpoint to its selected cache page."""
    (conv_pages, recurrent_pages), bases, layout = _state_pool(checkpoint_count + 1)
    table = torch.arange(1, checkpoint_count + 1, dtype=torch.int32).unsqueeze(0)
    conv_state = torch.stack(
        [
            torch.full((8, 3), checkpoint + 1, dtype=torch.bfloat16)
            for checkpoint in range(checkpoint_count)
        ],
        dim=0,
    ).unsqueeze(0)
    recurrent_state = torch.stack(
        [
            torch.full((2, 4, 3), checkpoint + 10, dtype=torch.float32)
            for checkpoint in range(checkpoint_count)
        ],
        dim=0,
    ).unsqueeze(0)
    writer = torch.compile(
        _Qwen3_5RecurrentGroupWriter(layout, 1),
        backend="eager",
        fullgraph=True,
    )

    marker = writer(conv_state, recurrent_state, bases[0], table)

    torch.testing.assert_close(marker, conv_state)
    for checkpoint, page in enumerate(range(1, checkpoint_count + 1)):
        torch.testing.assert_close(
            conv_pages[page],
            conv_state[0, checkpoint].transpose(0, 1),
        )
        torch.testing.assert_close(
            recurrent_pages[page],
            recurrent_state[0, checkpoint].transpose(-1, -2),
        )
