# SPDX-License-Identifier: Apache-2.0
"""Test that on-device top-p filtering follows vLLM's rule."""

import pytest
import torch
from vllm.v1.sample.ops.topk_topp_sampler import apply_top_k_top_p_pytorch

from vllm_neuron.functional.sampling import _top_p_filter


def _sorted(probs: torch.Tensor) -> torch.Tensor:
    return probs.sort(dim=-1, descending=True).values


def test_keeps_the_token_that_crosses_p():
    out = _top_p_filter(torch.tensor([[0.5, 0.5]]), torch.tensor([[0.6]]))
    torch.testing.assert_close(out, torch.tensor([[0.5, 0.5]]))


def test_docstring_example():
    out = _top_p_filter(torch.tensor([[0.4, 0.3, 0.2, 0.1]]), torch.tensor([[0.8]]))
    torch.testing.assert_close(out, torch.tensor([[4 / 9, 3 / 9, 2 / 9, 0.0]]))


def test_first_token_always_kept_and_p_one_keeps_all():
    probs = torch.tensor([[0.9, 0.06, 0.04], [0.5, 0.3, 0.2]])
    out = _top_p_filter(probs, torch.tensor([[0.0], [1.0]]))
    torch.testing.assert_close(out, torch.tensor([[1.0, 0.0, 0.0], [0.5, 0.3, 0.2]]))


@pytest.mark.parametrize("top_p", [0.1, 0.5, 0.8, 0.95])
def test_matches_vllm_support(top_p):
    gen = torch.Generator().manual_seed(0)
    logits = torch.randn(16, 64, generator=gen) * 3
    probs = _sorted(torch.softmax(logits, dim=-1))
    ours = _top_p_filter(probs, torch.full((16, 1), top_p))
    reference = apply_top_k_top_p_pytorch(
        probs.log().clone(), k=None, p=torch.full((16,), top_p), allow_cpu_sync=True
    )
    torch.testing.assert_close(ours > 0, torch.isfinite(reference))
