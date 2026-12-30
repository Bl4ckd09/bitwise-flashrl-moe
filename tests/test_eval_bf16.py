import statistics
import sys
from pathlib import Path

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from bitwise_flashrl_moe.grpo import math_answers_equiv
from eval_moe_bf16 import (
    aggregate_by_mode,
    compute_paired_delta,
    count_problem_overlap,
    merge_lora_delta,
)


def test_merge_lora_delta() -> None:
    base = torch.arange(6, dtype=torch.float32).reshape(2, 3)
    lora_A = torch.tensor([[1.0, 0.0, 2.0], [0.0, 1.0, 0.0]])
    lora_B = torch.tensor([[1.0, 0.5], [0.0, 1.0]])
    scale = 2.0
    got = merge_lora_delta(base, lora_A, lora_B, scale)
    expected = base + scale * (lora_B @ lora_A)
    assert torch.allclose(got, expected)


def test_aggregate_by_mode_mean_and_sample_std() -> None:
    records = [
        {"mode": "bitwise", "seed": 1, "accuracy": 0.4, "boxed_frac": 0.8},
        {"mode": "bitwise", "seed": 2, "accuracy": 0.6, "boxed_frac": 1.0},
        {"mode": "fp8_tis", "seed": 1, "accuracy": 0.5, "boxed_frac": 0.9},
    ]
    agg = aggregate_by_mode(records)
    assert agg["bitwise"]["n_seeds"] == 2
    assert agg["bitwise"]["accuracy_mean"] == pytest.approx(0.5)
    assert agg["bitwise"]["accuracy_std"] == pytest.approx(statistics.stdev([0.4, 0.6]))
    assert agg["bitwise"]["boxed_frac_mean"] == pytest.approx(0.9)
    assert agg["bitwise"]["boxed_frac_std"] == pytest.approx(statistics.stdev([0.8, 1.0]))
    assert agg["fp8_tis"]["accuracy_std"] == 0.0
    assert agg["fp8_tis"]["boxed_frac_mean"] == pytest.approx(0.9)


def test_math_answers_equiv_aime_leading_zeros() -> None:
    assert math_answers_equiv("042", "42")
    assert math_answers_equiv("42", "042")
    assert math_answers_equiv("000", "0")


def test_math_answers_equiv_fractions_and_decimals() -> None:
    assert math_answers_equiv("1/2", "0.5")
    assert math_answers_equiv("\\frac{1}{2}", "0.5")
    assert math_answers_equiv("\\dfrac{1}{2}", "1/2")
    assert math_answers_equiv("0.50", "0.5")


def test_math_answers_equiv_non_equal() -> None:
    assert not math_answers_equiv("1", "2")
    assert not math_answers_equiv("1/2", "1/3")
    assert not math_answers_equiv(None, "42")
    assert not math_answers_equiv("42", None)
    assert not math_answers_equiv("", "42")


def test_compute_paired_delta() -> None:
    got = compute_paired_delta(
        [True, True, False, False],
        [True, False, True, False],
    )
    assert got["delta_correct"] == 0
    assert got["delta_accuracy"] == pytest.approx(0.0)
    assert got["wins"] == 1
    assert got["losses"] == 1
    assert got["both_correct"] == 1
    assert got["both_wrong"] == 1


def test_count_problem_overlap() -> None:
    eval_rows = [
        {"problem": "Find $x+1$.", "prompt": "Solve step by step and end with \\boxed{answer}: Find $x+1$."},
        {"problem": "Unrelated contest item", "prompt": "Solve step by step and end with \\boxed{answer}: Unrelated contest item"},
    ]
    train_problems = ["Find x + 1!", "Another MATH train problem"]
    got = count_problem_overlap(eval_rows, train_problems)
    assert got["n_overlap"] == 1
    assert got["n_eval"] == 2
    assert got["n_train"] == 2
