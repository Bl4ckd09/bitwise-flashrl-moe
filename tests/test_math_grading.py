"""Exercise both evaluation loops with synthetic completions and no vLLM."""
import sys
from types import SimpleNamespace

import pytest

from bitwise_flashrl_moe.grpo import math_reward, normalize_answer
from scripts import eval_moe_bf16, train_grpo_moe


@pytest.mark.parametrize("evaluate", [train_grpo_moe.evaluate_heldout, eval_moe_bf16.evaluate_heldout])
@pytest.mark.parametrize("texts,correct,boxed_frac", [
    ([r"\boxed{1, 2}"], 0, 1.0),
    (["#### 12"], 1, 0.0),
    (["\\boxed{12\n#### 12"], 1, 0.0),
    ([r"\boxed{12} then \boxed{9"], 0, 0.0),
    ([r"\boxed{}", r"\boxed{   }", "12"], 0, 0.0),
    ([r"\boxed{\frac{1}{2}}"], 0, 1.0),
    ([r"\boxed{9} then \boxed{12}", "#### 12", "12", r"\boxed{0}"], 2, 0.5),
])
def test_boxed_fraction_is_independent_of_correctness(
    monkeypatch, evaluate, texts, correct, boxed_frac
):
    monkeypatch.setitem(sys.modules, "vllm", SimpleNamespace(SamplingParams=SimpleNamespace))
    rows = [{"prompt": "6 + 6?", "answer": "12"} for _ in texts]
    outputs = [
        SimpleNamespace(outputs=[SimpleNamespace(text=text, token_ids=[1])])
        for text in texts
    ]
    llm = SimpleNamespace(generate=lambda prompts, sampling: outputs)
    result = evaluate(llm, rows, max_tokens=32, seed=42)
    assert result["correct"] == correct
    assert result["accuracy"] == correct / len(rows)
    assert result["boxed_frac"] == boxed_frac


@pytest.mark.parametrize(("answer", "other"), [
    ("(1,23)", "(12,3)"),
    ("(1,250)", "(1250)"),
    ("1, 2", "12"),
    ("1, 250", "1250"),
    ("1 2", "12"),
    ("1 1/2", "11/2"),
    ("12,34", "1234"),
    ("1,,250", "1250"),
    ("1, 250/2", "1250/2"),
    ("1,250, 1/2", "1, 250, 1/2"),
    ("1,250, x", "1, 250, x"),
    (r"1,250, \frac{1}{2}", r"1, 250, \frac{1}{2}"),
    ("1,250, (2,3)", "1, 250, (2,3)"),
    ("(x, 1,250, y)", "(x, 1250, y)"),
    (r"\frac{1, 000}{3}", "1000/3"),
])
@pytest.mark.parametrize("use_equiv", [False, True])
def test_distinct_answers_keep_separators(answer, other, use_equiv):
    for pred, gold in [(answer, other), (other, answer)]:
        # The dataset loaders normalize gold before the reward function sees it.
        target = normalize_answer(gold)
        assert normalize_answer(target) == target
        assert math_reward(rf"\boxed{{{pred}}}", target, use_equiv=use_equiv) == 0.0
        assert math_reward(f"#### {pred}", target, format_bonus=0.1, use_equiv=use_equiv) == 0.1


@pytest.mark.parametrize(("answer", "expected"), [
    ("$1,250.00", "1250"),
    ("-12,345,678.90", "-12345678.90"),
    (r"\text{1,250}", "1250"),
    (r"\text {12}", "12"),
    (r"\text {a} + \text{b}", r"\text{a}+\text{b}"),
    ("1,000/3, x", "1000/3,x"),
    (r"\frac{1,000}{3}, x", "1000/3,x"),
    (r"\left(x\right., 1,250", r"\left(x\right.,1250"),
    (r"\frac 1 2", r"\frac12"),
    (r"\binom 5 2", r"\binom52"),
    ("1,250, 1/2", "1250,1/2"),
    ("1,250, x", "1250,x"),
    ("(1, 250)", "(1,250)"),
    (r"\frac{1}{ 2 }", "1/2"),
    (r"\frac{1,000}{3}", "1000/3"),
    ("1,000/2,000", "1000/2000"),
    (r"1,000\pi", r"1000\pi"),
    ("1,250%", "1250%"),
    ("- 1 ,250", "-1, 250"),
    ("1,250, 300", "1250,300"),
])
def test_answer_formatting_equivalence(answer, expected):
    assert normalize_answer(answer) == expected
    assert normalize_answer(expected) == expected
    assert math_reward(rf"\boxed{{{answer}}}", expected) == 1.0
