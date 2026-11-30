# SPDX-License-Identifier: Apache-2.0
"""CPU checks of full-vocabulary Gumbel-max sampling (vllm_neuron.functional.sampling, full_vocab_gumbel)."""

import pytest
import torch

import vllm_neuron.functional.sampling as sampling

# Chi-square critical value for 63 degrees of freedom at p = 0.001.
_CHI2_63_P001 = 103.44


def _chi_square(tokens: torch.Tensor, probs: torch.Tensor) -> float:
    counts = torch.bincount(tokens.long(), minlength=probs.numel()).double()
    expected = probs.double() * tokens.numel()
    return float(((counts - expected) ** 2 / expected).sum())


def _sharded_scores(monkeypatch, logits, temperature, world_size, seed):
    """Run _gumbel_sample on each simulated TP rank's vocab shard and return the per-rank scores."""
    monkeypatch.setattr(
        torch.distributed, "get_world_size", lambda group=None: world_size
    )
    monkeypatch.setattr(sampling, "_argmax_sample", lambda scores, group: scores)
    shard = logits.shape[-1] // world_size
    shards = []
    for rank in range(world_size):
        torch.manual_seed(seed)  # the ranks share one RNG stream
        local = logits[:, rank * shard : (rank + 1) * shard]
        shards.append(
            sampling._gumbel_sample(
                local, temperature, object(), torch.tensor(rank, dtype=torch.int32)
            )
        )
    return shards


@pytest.mark.parametrize("temperature", [1.0, 0.7])
def test_gumbel_matches_softmax(temperature):
    """Sampled frequencies follow softmax(logits / T) over the whole (uncapped) vocabulary."""
    torch.manual_seed(0)
    logits = torch.randn(64) * 2
    rows = 40000
    tokens = sampling.sample(
        logits.expand(rows, -1).clone(), temperature=temperature, full_vocab_gumbel=True
    )
    assert tokens.dtype == torch.int32
    assert _chi_square(tokens, torch.softmax(logits / temperature, -1)) < _CHI2_63_P001


def test_gumbel_greedy_rows_take_argmax():
    torch.manual_seed(1)
    logits = torch.randn(4, 300)
    temperature = torch.tensor([0.0, 1.0, 0.0, 1.0])
    tokens = sampling.sample(logits, temperature=temperature, full_vocab_gumbel=True)
    assert tokens[0] == logits[0].argmax() and tokens[2] == logits[2].argmax()


def test_gumbel_sharded_noise_is_independent_and_rank_consistent(monkeypatch):
    """Each rank keeps its own slice of one full-vocab noise draw: shards differ, and their concatenation
    equals the single-rank scores, so the distributed argmax picks the same token as one device would."""
    torch.manual_seed(2)
    logits = torch.randn(3, 256)
    temperature = torch.ones(3)
    shards = _sharded_scores(monkeypatch, logits, temperature, world_size=4, seed=7)
    noise = [shard - logits[:, i * 64 : (i + 1) * 64] for i, shard in enumerate(shards)]
    assert not torch.equal(noise[0], noise[1])
    monkeypatch.setattr(torch.distributed, "get_world_size", lambda group=None: 1)
    torch.manual_seed(7)
    full = sampling._gumbel_sample(logits, temperature, None, None)
    torch.testing.assert_close(torch.cat(shards, -1), full, rtol=0, atol=0)


def test_gumbel_sharded_distribution(monkeypatch):
    """The TP-sharded draw (argmax over concatenated shard scores) follows the full softmax."""
    torch.manual_seed(3)
    logits = torch.randn(64) * 2
    rows = 40000
    shards = _sharded_scores(
        monkeypatch, logits.expand(rows, -1).clone(), torch.ones(rows), 4, seed=11
    )
    tokens = torch.cat(shards, -1).argmax(-1)
    assert _chi_square(tokens, torch.softmax(logits, -1)) < _CHI2_63_P001


def test_capped_path_drops_tail_mass():
    """Control: the existing max_top_k path never samples outside the top max_top_k tokens."""
    torch.manual_seed(4)
    logits = torch.zeros(20000, 512)  # flat: half the mass lies outside the top 256
    tokens = sampling.sample(logits, temperature=1.0, max_top_k=256)
    top = torch.topk(logits[0], 256).indices
    assert torch.isin(tokens.long(), top).all()
    gumbel = sampling.sample(logits, temperature=1.0, full_vocab_gumbel=True)
    assert not torch.isin(gumbel.long(), top).all()
