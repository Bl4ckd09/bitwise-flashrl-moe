import statistics
import sys
from pathlib import Path

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from eval_moe_bf16 import aggregate_by_mode, merge_lora_delta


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
