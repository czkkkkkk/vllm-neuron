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


def _reference_logprobs(logits, temperature, tokens):
    """FP32 log_softmax(logits / T)[token] and vLLM's rank (tokens scored at least as high)."""
    temp = torch.where(
        temperature < sampling._SAMPLING_EPS, torch.ones_like(temperature), temperature
    )
    logprobs = torch.log_softmax(logits.float() / temp.unsqueeze(-1), dim=-1)
    chosen = logprobs.gather(-1, tokens.long().unsqueeze(-1))
    return chosen.squeeze(-1), (logprobs >= chosen).sum(-1)


def test_gumbel_logprobs_match_log_softmax():
    """return_logprobs gives the sampled token's full-vocabulary log-prob and rank, masked tokens included."""
    torch.manual_seed(5)
    logits = torch.randn(6, 300) * 3
    logits[:, 250:] = float(
        "-inf"
    )  # e.g. padded vocabulary or a structured-output mask
    temperature = torch.tensor([1.0, 0.7, 0.0, 1.3, 1.0, 2.0])
    tokens, logprobs, ranks = sampling.sample(
        logits, temperature=temperature, full_vocab_gumbel=True, return_logprobs=True
    )
    assert (
        tokens.dtype == torch.int32
        and logprobs.dtype == torch.float32
        and ranks.dtype == torch.int32
    )
    assert (tokens < 250).all() and tokens[2] == logits[2].argmax()
    expected, expected_ranks = _reference_logprobs(logits, temperature, tokens)
    torch.testing.assert_close(logprobs, expected, rtol=0, atol=1e-5)
    assert torch.equal(ranks.long(), expected_ranks)


def test_gumbel_logprobs_need_gumbel():
    with pytest.raises(ValueError, match="return_logprobs"):
        sampling.sample(torch.randn(2, 8), return_logprobs=True)


def test_gumbel_logprobs_sharded_match_single_rank(monkeypatch):
    """Simulated TP4 (one thread per rank, shared all_gather): every rank gets the full-vocabulary log-prob
    and rank, including a shard whose tokens are all masked."""
    import threading

    world_size = 4
    torch.manual_seed(6)
    logits = torch.randn(5, 256) * 2
    logits[:, 192:] = float("-inf")  # rank 3 owns only masked tokens
    temperature = torch.tensor([1.0, 0.5, 0.0, 1.0, 1.5])
    tokens = sampling.sample(logits, temperature=temperature, full_vocab_gumbel=True)
    expected, expected_ranks = _reference_logprobs(logits, temperature, tokens)

    barrier = threading.Barrier(world_size)
    slots = [None] * world_size
    local = threading.local()

    def gather(tensor, group):
        slots[local.rank] = tensor
        barrier.wait()
        stacked = torch.stack(list(slots))
        barrier.wait()  # every rank has read before the next gather overwrites the slots
        return stacked

    monkeypatch.setattr(sampling, "_gather_shards", gather)
    shard = logits.shape[-1] // world_size
    results = [None] * world_size

    def run(rank):
        local.rank = rank
        scaled, _ = sampling._temperature_scaled(
            logits[:, rank * shard : (rank + 1) * shard], temperature
        )
        results[rank] = sampling._sampled_token_logprobs(
            scaled, tokens, object(), torch.tensor(rank, dtype=torch.int32)
        )

    threads = [threading.Thread(target=run, args=(rank,)) for rank in range(world_size)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    for logprobs, ranks in results:
        torch.testing.assert_close(logprobs, expected, rtol=0, atol=1e-5)
        assert torch.equal(ranks.long(), expected_ranks)


def test_emitted_token_sampling_rows():
    """Spec decode: the j-th emitted token of request b maps to sampling row (rows before b) + j."""
    from vllm_neuron.nn.rejection_sampler import emitted_token_sampling_rows

    # drafts [2, 0, 3]: rows [d0 d0 b0 | b1 | d2 d2 d2 b2]; request 0 accepts all (+bonus),
    # request 1 emits its bonus, request 2 rejects its first draft (emits the boundary token).
    assert emitted_token_sampling_rows([2, 0, 3], [3, 1, 1]) == [0, 1, 2, 3, 4]
    assert emitted_token_sampling_rows([3, 3], [2, 4]) == [0, 1, 4, 5, 6, 7]
    with pytest.raises(ValueError):
        emitted_token_sampling_rows([1], [3])
