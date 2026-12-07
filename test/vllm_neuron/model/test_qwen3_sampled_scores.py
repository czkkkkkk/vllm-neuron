# SPDX-License-Identifier: Apache-2.0
"""Qwen3 must return the score representation consumed by its model runner."""

from types import SimpleNamespace

import pytest
import torch


@pytest.mark.parametrize("runner", ["v1", "v2", "v2_split"])
def test_gumbel_score_output(monkeypatch, runner):
    from vllm_neuron.model.neuron_config import NeuronConfig
    from vllm_neuron.model.qwen3 import model as qwen

    class Backbone(torch.nn.Module):
        def forward(self, *args, inputs_embeds, **kwargs):
            return inputs_embeds, []

    group = SimpleNamespace(
        world_size=1, rank_in_group=0, device_group=None, all_gather=lambda x, dim: x
    )
    monkeypatch.setattr(qwen, "get_tp_group", lambda: group)
    monkeypatch.setattr(qwen, "Qwen3Model", lambda cfg: Backbone())

    config = NeuronConfig.from_dict(
        {"max_logprobs": 4, "on_device_sampling_config": {"full_vocab_gumbel": True}}
    )
    if runner == "v1":
        config.return_sampled_token_scores = True
    model = qwen.Qwen3ForCausalLM.from_configs(
        {"hidden_size": 8, "vocab_size": 8, "torch_dtype": "float32"}, config
    )
    if runner == "v2_split":
        model.enable_split_sampling()

    with torch.no_grad():
        model.lm_head.weight.copy_(torch.eye(8))
        logits = torch.arange(16, dtype=torch.float32).reshape(2, 8)
        rows = torch.arange(2)
        sampled, scores = model(
            input_ids=rows,
            positions=rows,
            inputs_embeds=logits,
            sampling_positions=rows,
            sampling_params=torch.tensor([[-1.0, 1.0, 0.5]]).expand(2, -1),
            attn_metadata={
                "layers.0.self_attn": {"max_query_len": 1, "decode_token_threshold": 1}
            },
        )

    if runner == "v1":
        expected = (logits / 0.5).log_softmax(-1)
        selected = expected[rows, sampled.long()]
        torch.testing.assert_close(scores[:, 0], selected)
        ranks = (expected >= selected[:, None]).sum(-1)
        torch.testing.assert_close(scores[:, 1], ranks.float())
    else:
        torch.testing.assert_close(scores, logits)
