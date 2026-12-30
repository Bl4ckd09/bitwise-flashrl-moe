import pytest
import torch

from bitwise_flashrl_moe.grpo import (
    compute_group_advantages,
    extract_boxed,
    grpo_tis_loss_torch,
    math_reward,
    normalize_answer,
)


def test_extract_boxed_nested_and_last() -> None:
    text = "First \\boxed{10}, wait actually \\boxed{\\frac{1}{9}}."
    assert extract_boxed(text) == "\\frac{1}{9}"
    assert normalize_answer(extract_boxed(text)) == "1/9"


def test_extract_gsm8k_fallback() -> None:
    text = "Step 1... Therefore\n#### 1,250"
    assert extract_boxed(text) == "1,250"
    assert normalize_answer(extract_boxed(text)) == "1250"


def test_normalize_answer_text_and_decimal() -> None:
    assert normalize_answer("\\text{66}") == "66"
    assert normalize_answer("$1,250.0$") == "1250"
    assert normalize_answer(None) == ""


def test_math_reward_scoring() -> None:
    assert math_reward("Final: \\boxed{66.0}", "66") == 1.0
    assert math_reward("Final: \\boxed{65}", "66", format_bonus=0.1) == 0.1
    assert math_reward("No box here", "66", format_bonus=0.1) == 0.0


def test_group_advantages_zero_variance_safe() -> None:
    adv = compute_group_advantages([1.0, 1.0, 0.0, 1.0], group_size=2)
    assert adv[0] == 0.0
    assert adv[1] == 0.0
    assert adv[2] == pytest.approx(-1.0)
    assert adv[3] == pytest.approx(1.0)


def test_group_advantages_invalid_size() -> None:
    with pytest.raises(ValueError):
        compute_group_advantages([1.0, 0.0, 1.0], group_size=2)


def test_grpo_tis_kl0_ratio_one() -> None:
    logp = torch.tensor([-0.5, -1.2, -0.3], dtype=torch.float32)
    adv = torch.tensor([1.0, -1.0, 0.5], dtype=torch.float32)
    mask = torch.ones(3, dtype=torch.float32)
    loss, metrics = grpo_tis_loss_torch(logp, logp.clone(), adv, mask, tis_clip=2.0)
    assert metrics["mean_is_ratio"] == pytest.approx(1.0)
    assert metrics["max_is_ratio"] == pytest.approx(1.0)
    assert metrics["tis_clip_frac"] == 0.0
    expected = float((-(adv * logp * mask).sum() / mask.sum()).item())
    assert float(loss.item()) == pytest.approx(expected)


def test_grpo_tis_clip_none_and_clipped() -> None:
    logp_train = torch.tensor([0.0, 0.0], dtype=torch.float32)
    logp_rollout = torch.tensor([-2.0, -2.0], dtype=torch.float32)
    adv = torch.tensor([1.0, 1.0], dtype=torch.float32)
    mask = torch.ones(2, dtype=torch.float32)
    raw_ratio = float(torch.exp(torch.tensor(2.0)).item())

    _, unclipped = grpo_tis_loss_torch(
        logp_train, logp_rollout, adv, mask, tis_clip=None
    )
    assert unclipped["tis_clip_frac"] == 0.0
    assert unclipped["mean_is_ratio"] == pytest.approx(raw_ratio)
    assert unclipped["max_is_ratio"] == pytest.approx(raw_ratio)

    _, clipped = grpo_tis_loss_torch(
        logp_train, logp_rollout, adv, mask, tis_clip=2.0
    )
    assert clipped["tis_clip_frac"] == pytest.approx(1.0)
    assert clipped["mean_is_ratio"] == pytest.approx(raw_ratio)
    assert clipped["max_is_ratio"] == pytest.approx(raw_ratio)


def test_dr_grpo_advantages_and_fixed_length_norm():
    import torch
    from bitwise_flashrl_moe.grpo import compute_group_advantages, grpo_tis_loss_torch

    adv_dr = compute_group_advantages([1.0, 0.0, 0.0, 0.0], group_size=4, normalize_std=False)
    assert abs(adv_dr[0] - 0.75) < 1e-6
    assert abs(adv_dr[1] - (-0.25)) < 1e-6

    lp = torch.tensor([-1.0, -1.0], requires_grad=True)
    roll = lp.detach().clone()
    adv = torch.tensor([1.0, 1.0])
    mask = torch.tensor([1.0, 1.0])
    loss_grpo, _ = grpo_tis_loss_torch(lp, roll, adv, mask, tis_clip=2.0, length_norm=None)
    loss_dr, _ = grpo_tis_loss_torch(lp, roll, adv, mask, tis_clip=2.0, length_norm=2048.0)
    # GRPO divides sum (2.0) by 2 -> 1.0; Dr. GRPO divides sum (2.0) by 2048.0
    assert abs(loss_grpo.item() - 1.0) < 1e-5
    assert abs(loss_dr.item() - (2.0 / 2048.0)) < 1e-7


def test_gspo_sequence_level_is_and_ppo_clipping():
    from bitwise_flashrl_moe.grpo import gspo_loss_torch

    # 1. On-policy (logp_train == logp_rollout): s_i == 1.0, uniform gradient -adv / N
    lp = torch.tensor([-1.0, -2.0, -0.5, -1.5], requires_grad=True)
    roll = lp.detach().clone()
    adv = torch.full_like(lp, 1.0)
    mask = torch.ones_like(lp)
    loss, m = gspo_loss_torch(lp, roll, adv, mask, clip_eps=0.1)
    assert m["mean_is_ratio"] == pytest.approx(1.0)
    assert m["tis_clip_frac"] == 0.0
    loss.backward()
    assert torch.allclose(lp.grad, torch.full_like(lp, -0.25), atol=1e-6)

    # 2. Positive advantage clipped when s_i > 1 + eps -> zero gradient
    lp_hi = torch.tensor([0.0, 0.0], requires_grad=True)
    roll_lo = torch.tensor([-0.5, -0.5])  # s_i = exp(0.5) = 1.6487 > 1.1
    loss_hi, m_hi = gspo_loss_torch(lp_hi, roll_lo, torch.ones(2), torch.ones(2), clip_eps=0.1)
    assert m_hi["tis_clip_frac"] == 1.0
    loss_hi.backward()
    assert torch.allclose(lp_hi.grad, torch.zeros(2))

    # 3. Negative advantage NOT clipped when s_i > 1 + eps -> nonzero gradient pushing prob down
    lp_neg = torch.tensor([0.0, 0.0], requires_grad=True)
    loss_neg, m_neg = gspo_loss_torch(lp_neg, roll_lo, -torch.ones(2), torch.ones(2), clip_eps=0.1)
    assert m_neg["tis_clip_frac"] == 0.0
    loss_neg.backward()
    assert (lp_neg.grad > 0).all()


def test_ppo_token_level_clipping_advantage_aware():
    from bitwise_flashrl_moe.grpo import ppo_loss_torch

    # Token 0: r=exp(0.5)>1.1 with adv=+1 -> clipped (zero grad); Token 1: r=1.0 -> unclipped
    lp = torch.tensor([0.0, -1.0], requires_grad=True)
    roll = torch.tensor([-0.5, -1.0])
    adv = torch.tensor([1.0, 1.0])
    mask = torch.ones(2)
    loss, m = ppo_loss_torch(lp, roll, adv, mask, clip_eps=0.1)
    assert m["tis_clip_frac"] == pytest.approx(0.5)
    loss.backward()
    assert lp.grad[0].item() == pytest.approx(0.0)
    assert lp.grad[1].item() == pytest.approx(-0.5)

    # Same ratios with negative advantage -> neither token clipped
    lp2 = torch.tensor([0.0, -1.0], requires_grad=True)
    loss2, m2 = ppo_loss_torch(lp2, roll, -adv, mask, clip_eps=0.1)
    assert m2["tis_clip_frac"] == pytest.approx(0.0)
    loss2.backward()
    assert lp2.grad[0].item() > 0.0
    assert lp2.grad[1].item() > 0.0


def test_filter_active_prompt_groups():
    from bitwise_flashrl_moe.grpo import filter_active_prompt_groups

    # Group 0: all 0s (inactive), Group 1: mixed (active), Group 2: all 1s (inactive), Group 3: mixed (active)
    rewards = [0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.1, 0.0, 1.0, 1.0, 1.0, 1.0, 0.1, 0.0, 0.0, 0.0]
    active, zero_var = filter_active_prompt_groups(rewards, group_size=4)
    assert active == [1, 3]
    assert zero_var == [0, 2]


def test_chunked_lm_head_logprobs_matches_full_and_grads():
    import torch.nn.functional as F
    from bitwise_flashrl_moe.grpo import chunked_lm_head_logprobs

    torch.manual_seed(0)
    n_tok, hidden, vocab = 25, 16, 64
    h_ref = torch.randn(n_tok, hidden, dtype=torch.float32, requires_grad=True)
    h_chk = h_ref.detach().clone().requires_grad_(True)
    w = torch.randn(vocab, hidden, dtype=torch.float32)
    targets = torch.randint(0, vocab, (n_tok,), dtype=torch.long)

    ref_lps = F.log_softmax(F.linear(h_ref, w).float(), dim=-1).gather(-1, targets.unsqueeze(-1)).squeeze(-1)
    chk_lps = chunked_lm_head_logprobs(h_chk, w, targets, chunk_size=7)

    assert torch.allclose(chk_lps, ref_lps, atol=1e-6, rtol=0.0)
    ref_lps.sum().backward()
    chk_lps.sum().backward()
    assert torch.allclose(h_chk.grad, h_ref.grad, atol=1e-5, rtol=0.0)


def test_should_stop_ppo_epochs_triggers():
    from bitwise_flashrl_moe.grpo import should_stop_ppo_epochs

    assert should_stop_ppo_epochs(0.10, 0.005, max_clip_frac=0.25, target_kl=0.02) == (False, None)
    assert should_stop_ppo_epochs(0.25, 0.005, max_clip_frac=0.25, target_kl=0.02) == (True, "clip_frac")
    assert should_stop_ppo_epochs(0.0, 0.021, max_clip_frac=0.25, target_kl=0.02) == (True, "target_kl")
    assert should_stop_ppo_epochs(0.50, 0.10, max_clip_frac=0.0, target_kl=0.0) == (False, None)


def _run_ppo_epochs(clip_fracs, adaptive=True, mode="bitwise_fp8"):
    import ast
    import time
    from pathlib import Path
    from types import SimpleNamespace
    from bitwise_flashrl_moe.grpo import should_stop_ppo_epochs

    # Run the real mini-epoch loop and post-loop sync from the trainer script without loading a GPU model.
    tree = ast.parse((Path(__file__).resolve().parents[1] / "scripts/train_grpo_moe.py").read_text())
    body = next(n for n in ast.walk(tree) if isinstance(n, ast.For) and getattr(n.target, "id", "") == "step").body
    src = [ast.unparse(n) for n in body]
    start = next(i for i, s in enumerate(src) if s.startswith("weights_dirty"))
    end = next(i for i, s in enumerate(src) if s.startswith("sync_sec"))
    code = compile(ast.Module(body=body[start : end + 1], type_ignores=[]), "train_grpo_moe.py", "exec")

    w = torch.zeros(1, requires_grad=True)
    syncs, clips = [], iter(clip_fracs)

    def backward(items, requires_grad, log_metrics):
        (w + 1.0).sum().backward()
        ns["n_active"] += 1
        ns["clip_frac_accum"] += next(clips)

    ns = dict(
        torch=torch, time=time, train_t0=time.perf_counter(), should_stop_ppo_epochs=should_stop_ppo_epochs,
        llm=None, is_fp8=True, use_sleep_offload=False,
        args=SimpleNamespace(ppo_epochs=len(clip_fracs), adaptive_ppo_epochs=adaptive,
                             max_clip_frac=0.25, target_kl=0.02, pack_batch=True, pack_max_tokens=8192, mode=mode),
        optimizer=torch.optim.SGD([w], lr=1.0),
        trainer=SimpleNamespace(parameters=lambda: [w], iter_vllm_merged_weights=lambda: [("w", w)]),
        sync_lora_to_vllm=lambda *a, **k: syncs.append(1) or 0.5,
        active_items=[({}, 1.0)], inactive_items=[],
        _chunk_by_tokens=lambda items, max_toks: [items] if items else [],
        _sample_device_used_gib=lambda: (0.0, 0.0), peak_device_used_gib=0.0,
        _process_packed_group=backward,
        n_active=0, clip_frac_accum=0.0, abs_log_ratio_accum=0.0,
        ppo_epochs_run=0, ppo_stop_reason=None, epoch_clip_fracs=[], epoch_abs_log_ratios=[],
    )
    exec(code, ns)
    assert ns["ppo_epochs_run"] == round(-w.item())
    ns["n_syncs"], ns["grad_cleared"] = len(syncs), w.grad is None
    return ns


def test_weights_dirty_skips_redundant_post_loop_sync():
    # Epoch 1 is rejected right after the mid-epoch sync, so only that one sync runs.
    ns = _run_ppo_epochs([0.0, 0.5, 0.0])
    assert ns["ppo_stop_reason"] == "clip_frac"
    assert (ns["n_syncs"], ns["sync_skipped"], ns["sync_sec"]) == (1, True, 0.0)

    # The final epoch stepped without a mid-epoch sync, so the post-loop sync still runs.
    ns = _run_ppo_epochs([0.0, 0.0, 0.0])
    assert (ns["n_syncs"], ns["sync_skipped"], ns["sync_sec"]) == (3, False, 0.5)

    # Modes without mid-epoch sync must sync after an early stop.
    ns = _run_ppo_epochs([0.0, 0.5, 0.0], mode="fp8_gspo")
    assert (ns["n_syncs"], ns["sync_skipped"], ns["sync_sec"]) == (1, False, 0.5)


def test_should_stop_ppo_epochs_before_optimizer_step():
    def run(clip_fracs, adaptive=True):
        ns = _run_ppo_epochs(clip_fracs, adaptive)
        mid_syncs = ns["n_syncs"] - (not ns["sync_skipped"])
        return ns["ppo_epochs_run"], mid_syncs, ns["ppo_stop_reason"], ns["epoch_clip_fracs"], ns["grad_cleared"]

    # Epoch 0 steps even over threshold; epoch 1 is recorded but discarded before stepping.
    assert run([0.5, 0.5, 0.0]) == (1, 1, "clip_frac", [0.5, 0.5], True)
    # The final epoch is also checked before stepping.
    assert run([0.0, 0.0, 0.5]) == (2, 2, "clip_frac", [0.0, 0.0, 0.5], True)
    assert run([0.0, 0.0, 0.0])[:3] == (3, 2, None)
    assert run([0.5, 0.5, 0.5], adaptive=False)[:3] == (3, 2, None)


def test_gib_conversion_and_unmeasured_flip_rate(monkeypatch):
    from pathlib import Path

    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    from train_grpo_moe import _mean_expert_flip_rate, _sample_device_used_gib

    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda: (20 * 1024**3, 80 * 1024**3))
    used, total = _sample_device_used_gib()
    assert (used, total) == (60.0, 80.0)
    assert used != pytest.approx(60 * 1024**3 / 1e9)

    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    assert _sample_device_used_gib() == (0.0, 0.0)

    def mean_flip(*rates):
        return _mean_expert_flip_rate([{"expert_flip_rate": {"any_flip_frac": r}} for r in rates])

    assert mean_flip(None, None) is None
    assert mean_flip() is None
    assert mean_flip(None, 0.0) == 0.0
    assert mean_flip(0.2, None, 0.4) == pytest.approx(0.3)
