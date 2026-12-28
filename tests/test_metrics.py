import pytest

from bitwise_flashrl_moe.metrics import (
    compute_expert_flip_rate,
    compute_logprob_mismatch,
)


def test_zero_expert_flips() -> None:
    r = [[0, 1, 2, 3, 4, 5, 6, 7], [10, 11, 12, 13, 14, 15, 16, 17]]
    t = [[7, 6, 5, 4, 3, 2, 1, 0], [10, 11, 12, 13, 14, 15, 16, 17]]
    stats = compute_expert_flip_rate(r, t)
    assert stats.num_slots == 2
    assert stats.top_k == 8
    assert stats.exact_set_match_frac == 1.0
    assert stats.any_flip_frac == 0.0
    assert stats.mean_experts_flipped == 0.0
    assert stats.mean_jaccard == 1.0


def test_partial_expert_flip_metrics() -> None:
    # Slot 0: exact match; Slot 1: 2 of 8 experts flipped -> inter=6, union=10, jaccard=0.6
    r = [[0, 1, 2, 3, 4, 5, 6, 7], [0, 1, 2, 3, 4, 5, 6, 7]]
    t = [[0, 1, 2, 3, 4, 5, 6, 7], [0, 1, 2, 3, 4, 5, 8, 9]]
    stats = compute_expert_flip_rate(r, t)
    assert stats.exact_set_match_frac == pytest.approx(0.5)
    assert stats.any_flip_frac == pytest.approx(0.5)
    assert stats.mean_experts_flipped == pytest.approx(1.0)
    assert stats.mean_jaccard == pytest.approx(0.8)


def test_logprob_mismatch_exact() -> None:
    s = compute_logprob_mismatch([-0.5, -1.2], [-0.5, -1.2])
    assert s.bitwise_exact_frac == 1.0
    assert s.kl_k3 == 0.0
    assert s.max_abs_diff == 0.0
