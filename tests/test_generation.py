import sys
from types import SimpleNamespace as NS

import pytest

from bitwise_flashrl_moe.generation import checked_generate
from scripts import eval_moe_bf16, train_grpo_moe


def fake_llm(sizes):
    outputs = [
        NS(outputs=[NS(text=rf"\boxed{{{i}}}", token_ids=[i]) for _ in range(size)])
        for i, size in enumerate(sizes)
    ]
    return NS(outputs=outputs, generate=lambda prompts, sampling: outputs)


@pytest.mark.parametrize("sizes", [(3, 5), (5, 3), (0, 8)])
def test_reject_uneven_groups_even_when_total_is_correct(sizes):
    with pytest.raises(ValueError, match="expected 4 completions"):
        checked_generate(fake_llm(sizes), ["a", "b"], NS(n=4))


def test_complete_groups_keep_order_and_empty_token_sequences():
    llm = fake_llm([4, 4])
    llm.outputs[0].outputs[0].token_ids = []
    groups = checked_generate(llm, ["a", "b"], NS(n=4))
    assert [[seq.token_ids for seq in group.outputs] for group in groups] == [
        [[], [0], [0], [0]], [[1], [1], [1], [1]]
    ]


def test_reject_zero_requested_completions():
    with pytest.raises(ValueError, match="positive"):
        checked_generate(fake_llm([0]), ["a"], NS(n=0))


@pytest.fixture(params=[train_grpo_moe.evaluate_heldout, eval_moe_bf16.evaluate_heldout])
def evaluate(request, monkeypatch):
    monkeypatch.setitem(sys.modules, "vllm", NS(SamplingParams=NS))
    rows = [{"prompt": "a", "answer": "0"}, {"prompt": "b", "answer": "1"}]
    return lambda sizes: request.param(fake_llm(sizes), rows, max_tokens=8, seed=42)


@pytest.mark.parametrize("sizes", [(1,), (1, 1, 1), (1, 0), (1, 2)])
def test_eval_requires_one_completion_per_prompt(evaluate, sizes):
    with pytest.raises(ValueError, match="expected"):
        evaluate(sizes)


def test_eval_complete_batch(evaluate):
    metrics = evaluate((1, 1))
    assert metrics["num_samples"] == metrics["correct"] == metrics["total_tokens"] == 2
    assert metrics["accuracy"] == 1.0
