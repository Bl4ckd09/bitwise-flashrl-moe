from __future__ import annotations

import math
import re
from typing import Sequence


def extract_last_boxed(text: str) -> str | None:
    """Return stripped contents of the last \\boxed{...}, or None if absent or unclosed."""
    idx = text.rfind("\\boxed{")
    if idx != -1:
        start = idx + len("\\boxed{")
        depth = 1
        pos = start
        while pos < len(text) and depth > 0:
            ch = text[pos]
            if ch == "{":
                depth += 1
            elif ch == "}":
                depth -= 1
            pos += 1
        if depth == 0:
            return text[start : pos - 1].strip()
    return None


def extract_boxed(text: str) -> str | None:
    """Extract an answer for scoring, allowing the GSM8K fallback."""
    boxed = extract_last_boxed(text)
    if boxed is not None:
        return boxed

    # Fallback for GSM8K "#### <answer>" format
    m = re.findall(r"####\s*([^\n]+)", text)
    if m:
        return m[-1].strip()
    return None


_INTEGER = r"[+-]?(?:\d+|[1-9]\d{0,2}(?:,\d{3})+)"
_SCALAR = re.compile(rf"{_INTEGER}(?:\.\d+)?(?:\\?%|\\pi)?")
_TEX_FRACTION = re.compile(rf"\\d?frac\{{({_INTEGER})\}}\{{({_INTEGER})\}}")
_FRACTION = re.compile(rf"{_INTEGER}/{_INTEGER}")


def _normalize_numbers(s: str) -> str:
    # In these unbraced TeX commands each digit is a separate argument.
    s = re.sub(r"(\\(?:d?frac|binom)) *([0-9]) +([0-9])", r"\1\2\3", s)
    # Split at spaced commas before compacting TeX whitespace. A comma in
    # a tuple or another composite expression must never disappear.
    parts = [
        re.sub(r"(?<!\d) | (?!\d)", "", part)
        for part in re.split(r" , ?|, ", s)
    ]
    # Normalize each scalar even when another list item is a fraction or
    # variable. Within brackets a comma can instead delimit coordinates.
    depth = 0
    for i, part in enumerate(parts):
        if depth == 0:
            frac = _TEX_FRACTION.fullmatch(part)
            if frac:
                part = f"{frac[1]}/{frac[2]}"
            if _SCALAR.fullmatch(part) or _FRACTION.fullmatch(part):
                parts[i] = part.replace(",", "")
                continue
        # TeX permits an invisible delimiter on either side of a group.
        for c in part.replace(r"\left.", "(").replace(r"\right.", ")"):
            if c in "([{":
                depth += 1
            elif c in ")]}":
                depth = max(0, depth - 1)
    compact = ",".join(parts)
    # Do not let a second normalization pass turn a spaced list into a scalar.
    if len(parts) > 1 and any(p.fullmatch(compact) for p in (_SCALAR, _FRACTION, _TEX_FRACTION)):
        return ", ".join(parts)
    return compact


def normalize_answer(ans: str | None) -> str:
    if ans is None:
        return ""
    s = ans.replace("$", "").strip().rstrip(".").strip()
    # Strip outer \text{...}
    s = re.sub(r"\\text\s+\{", r"\\text{", s)
    if s.startswith(r"\text{") and s.endswith("}"):
        depth = 0
        for i, c in enumerate(s):
            if c == "{":
                depth += 1
            elif c == "}":
                depth -= 1
                if depth == 0:
                    if i == len(s) - 1:
                        s = s[len(r"\text{"):-1]
                    break
    s = _normalize_numbers(" ".join(s.split()))
    # Normalize integer-valued decimals like "66.0" -> "66"
    if re.fullmatch(r"-?\d+\.0+", s):
        s = s.split(".", 1)[0]
    return s


def _parse_math_number(ans: str) -> float | None:
    s = normalize_answer(ans).replace("\\dfrac", "\\frac")
    frac = re.fullmatch(r"\\frac\{(-?\d+(?:\.\d+)?)\}\{(-?\d+(?:\.\d+)?)\}", s)
    if frac:
        den = float(frac.group(2))
        return None if den == 0.0 else float(frac.group(1)) / den
    slash = re.fullmatch(r"(-?\d+(?:\.\d+)?)/(-?\d+(?:\.\d+)?)", s)
    if slash:
        den = float(slash.group(2))
        return None if den == 0.0 else float(slash.group(1)) / den
    try:
        return float(s)
    except ValueError:
        return None


def math_answers_equiv(pred: str | None, gold: str | None) -> bool:
    """True if pred matches gold by normalize, AIME ints, 1e-6 numeric, or sympy."""
    if pred is None or gold is None:
        return False
    np_, ng = normalize_answer(pred), normalize_answer(gold)
    if np_ and ng and np_ == ng:
        return True
    if re.fullmatch(r"-?\d+", np_ or "") and re.fullmatch(r"-?\d+", ng or ""):
        if int(np_) == int(ng):
            return True
    fp, fg = _parse_math_number(pred), _parse_math_number(gold)
    if fp is not None and fg is not None and abs(fp - fg) <= 1e-6:
        return True
    try:
        import sympy

        def _sym(s: str):
            t = normalize_answer(s).replace("\\dfrac", "\\frac")
            t = re.sub(r"\\frac\{([^{}]+)\}\{([^{}]+)\}", r"((\1)/(\2))", t)
            t = t.replace("^", "**")
            return sympy.simplify(sympy.sympify(t))

        diff = sympy.simplify(_sym(pred) - _sym(gold))
        return bool(diff == 0)
    except Exception:
        return False


def math_reward(
    completion: str,
    gold: str,
    format_bonus: float = 0.0,
    use_equiv: bool = False,
) -> float:
    """Binary verifiable math reward with optional small format bonus."""
    pred = extract_boxed(completion)
    if pred is None:
        return 0.0
    matched = math_answers_equiv(pred, gold) if use_equiv else (
        normalize_answer(pred) == normalize_answer(gold)
    )
    if matched:
        return 1.0
    return format_bonus


def compute_group_advantages(
    rewards: Sequence[float],
    group_size: int,
    eps: float = 1e-8,
    normalize_std: bool = True,
) -> list[float]:
    """GRPO / Dr. GRPO group-relative advantages.

    Groups with zero reward variance get 0.0 advantage (no noisy gradient).
    When normalize_std=False (Dr. GRPO), uses mean-centered rewards (r - mean)
    without dividing by std to remove difficulty weighting bias.
    """
    if group_size <= 0:
        raise ValueError("group_size must be positive.")
    if len(rewards) % group_size != 0:
        raise ValueError(
            f"len(rewards)={len(rewards)} must be divisible by group_size={group_size}"
        )

    advantages: list[float] = []
    for start in range(0, len(rewards), group_size):
        grp = [float(r) for r in rewards[start : start + group_size]]
        mean = sum(grp) / group_size
        var = sum((r - mean) ** 2 for r in grp) / group_size
        std = math.sqrt(var)
        if std < eps:
            advantages.extend([0.0] * group_size)
        elif normalize_std:
            advantages.extend([(r - mean) / (std + eps) for r in grp])
        else:
            advantages.extend([r - mean for r in grp])
    return advantages


def grpo_tis_loss_torch(
    logp_train,
    logp_rollout,
    advantages,
    mask,
    tis_clip: float | None = 2.0,
    logp_ref=None,
    kl_beta: float = 0.0,
    length_norm: float | None = None,
):
    """Differentiable PyTorch GRPO / Dr. GRPO loss with FlashRL Token-level Importance Sampling.

    Uses stop-gradient importance weights:
        w_t = clamp(exp(logp_train.detach() - logp_rollout), max=tis_clip)
        L_pg = -sum(w_t * A_t * logp_train * mask) / denom

    When length_norm is set (Dr. GRPO, e.g. max_tokens), denom = length_norm to eliminate
    per-sequence response-length bias; otherwise denom = sum(mask).
    """
    import torch

    diff = (logp_train.detach() - logp_rollout).clamp(-20.0, 20.0)
    is_ratio = torch.exp(diff)
    if tis_clip is not None:
        clipped = (is_ratio > tis_clip).to(mask.dtype)
        weights = is_ratio.clamp(max=tis_clip)
    else:
        clipped = torch.zeros_like(mask)
        weights = is_ratio

    tok_count = mask.sum().clamp(min=1.0)
    pg_denom = float(length_norm) if (length_norm is not None and length_norm > 0) else tok_count
    pg_loss = -(weights * advantages * logp_train * mask).sum() / pg_denom

    kl_loss = torch.zeros((), device=logp_train.device, dtype=logp_train.dtype)
    if kl_beta > 0.0 and logp_ref is not None:
        ref_diff = (logp_ref - logp_train).clamp(-20.0, 20.0)
        k3 = torch.exp(ref_diff) - ref_diff - 1.0
        kl_loss = (k3 * mask).sum() / tok_count

    total_loss = pg_loss + kl_beta * kl_loss
    metrics = {
        "pg_loss": float(pg_loss.detach().item()),
        "kl_loss": float(kl_loss.detach().item()),
        "tis_clip_frac": float((clipped * mask).sum().item() / tok_count.item()),
        "mean_is_ratio": float((is_ratio * mask).sum().item() / tok_count.item()),
        "max_is_ratio": float((is_ratio * mask).max().item()),
    }
    return total_loss, metrics


def gspo_loss_torch(
    logp_train,
    logp_rollout,
    advantages,
    mask,
    clip_eps: float = 0.1,
):
    """Differentiable Group Sequence Policy Optimization (GSPO) loss (Qwen3-MoE).

    Computes sequence-level geometric-mean importance ratio:
        s_i = exp((1 / |y_i|) * sum_t (logp_train_t - logp_rollout_t))
    and applies PPO clipping at the sequence level:
        L = -min(s_i * A_i, clip(s_i, 1 - eps, 1 + eps) * A_i)
    """
    import torch

    tok_count = mask.sum().clamp(min=1.0)
    log_ratio_seq = ((logp_train - logp_rollout) * mask).sum() / tok_count
    s_i = torch.exp(log_ratio_seq.clamp(-20.0, 20.0))
    s_clipped = torch.clamp(s_i, 1.0 - clip_eps, 1.0 + clip_eps)
    adv_scalar = (advantages * mask).sum() / tok_count
    surr1 = s_i * adv_scalar
    surr2 = s_clipped * adv_scalar
    pg_loss = -torch.minimum(surr1, surr2)

    s_val = float(s_i.detach().item())
    abs_log_val = float(log_ratio_seq.detach().abs().item())
    is_clipped = 1.0 if float(surr2.detach().item()) < float(surr1.detach().item()) else 0.0
    metrics = {
        "pg_loss": float(pg_loss.detach().item()),
        "kl_loss": 0.0,
        "tis_clip_frac": is_clipped,
        "mean_is_ratio": s_val,
        "max_is_ratio": s_val,
        "mean_abs_log_ratio": abs_log_val,
    }
    return pg_loss, metrics


def ppo_loss_torch(
    logp_train,
    logp_rollout,
    advantages,
    mask,
    clip_eps: float = 0.1,
):
    """Differentiable token-level PPO clipped surrogate loss.

    Computes per-token importance ratio r_t = exp(logp_train_t - logp_rollout_t)
    and applies advantage-aware PPO clipping:
        L = -sum(min(r_t * A_t, clip(r_t, 1 - eps, 1 + eps) * A_t) * mask) / sum(mask)
    """
    import torch

    tok_count = mask.sum().clamp(min=1.0)
    log_ratio = (logp_train - logp_rollout).clamp(-20.0, 20.0)
    ratio = torch.exp(log_ratio)
    ratio_clipped = torch.clamp(ratio, 1.0 - clip_eps, 1.0 + clip_eps)
    surr1 = ratio * advantages
    surr2 = ratio_clipped * advantages
    pg_loss = -(torch.minimum(surr1, surr2) * mask).sum() / tok_count

    active_clipped = (surr2 < surr1).to(mask.dtype)
    abs_log_mean = float((log_ratio.detach().abs() * mask).sum().item() / tok_count.item())
    metrics = {
        "pg_loss": float(pg_loss.detach().item()),
        "kl_loss": 0.0,
        "tis_clip_frac": float((active_clipped * mask).sum().item() / tok_count.item()),
        "mean_is_ratio": float((ratio.detach() * mask).sum().item() / tok_count.item()),
        "max_is_ratio": float(ratio.detach().max().item()),
        "mean_abs_log_ratio": abs_log_mean,
    }
    return pg_loss, metrics


def should_stop_ppo_epochs(
    clip_frac: float,
    mean_abs_log_ratio: float,
    max_clip_frac: float = 0.25,
    target_kl: float = 0.02,
) -> tuple[bool, str | None]:
    """Adaptive PPO/GSPO mini-epoch early-stopping rule.

    Stops reusing the current rollout batch once either the advantage-aware clip fraction
    reaches max_clip_frac or the mean sequence/token |log ratio| reaches target_kl.
    """
    if max_clip_frac > 0.0 and clip_frac >= max_clip_frac:
        return True, "clip_frac"
    if target_kl > 0.0 and mean_abs_log_ratio >= target_kl:
        return True, "target_kl"
    return False, None


def filter_active_prompt_groups(
    rewards: Sequence[float],
    group_size: int,
    eps: float = 1e-8,
) -> tuple[list[int], list[int]]:
    """Partition prompt group indices into active (non-zero reward variance) and zero-variance.

    Used by DAPO dynamic sampling to discard all-correct and all-wrong groups that
    would produce zero advantages and zero gradient signal.
    """
    if group_size <= 0:
        raise ValueError("group_size must be positive.")
    if len(rewards) % group_size != 0:
        raise ValueError(
            f"len(rewards)={len(rewards)} must be divisible by group_size={group_size}"
        )
    active: list[int] = []
    zero_var: list[int] = []
    num_groups = len(rewards) // group_size
    for g in range(num_groups):
        grp = [float(r) for r in rewards[g * group_size : (g + 1) * group_size]]
        if (max(grp) - min(grp)) > eps:
            active.append(g)
        else:
            zero_var.append(g)
    return active, zero_var


def chunked_lm_head_logprobs(
    hidden_states,
    lm_head_weight,
    target_ids,
    chunk_size: int = 1024,
):
    """Compute target token log-probabilities in chunks without materializing full (N, V) logits.

    Under VLLM_BATCH_INVARIANT=1, F.linear is row-wise batch-invariant and F.log_softmax
    is row-wise, so chunked log-probs are bit-exact to full-sequence logits while cutting
    peak lm_head + log_softmax HBM from O(N * V) to O(chunk_size * V).
    """
    import torch
    import torch.nn.functional as F
    import torch.utils.checkpoint as ckpt

    n_tokens = int(hidden_states.shape[0])
    if n_tokens == 0:
        return torch.empty((0,), dtype=torch.float32, device=hidden_states.device)
    step = n_tokens if (chunk_size <= 0 or chunk_size >= n_tokens) else int(chunk_size)

    def _chunk_fn(h_slice, w, t_slice):
        logits = F.linear(h_slice, w)
        log_probs = F.log_softmax(logits.float(), dim=-1)
        return log_probs.gather(-1, t_slice.unsqueeze(-1)).squeeze(-1)

    use_ckpt = torch.is_grad_enabled() and (hidden_states.requires_grad or lm_head_weight.requires_grad)
    out_chunks = []
    for start in range(0, n_tokens, step):
        end = min(start + step, n_tokens)
        h_s = hidden_states[start:end]
        t_s = target_ids[start:end]
        if use_ckpt:
            lp_s = ckpt.checkpoint(
                _chunk_fn, h_s, lm_head_weight, t_s, use_reentrant=False
            )
        else:
            lp_s = _chunk_fn(h_s, lm_head_weight, t_s)
        out_chunks.append(lp_s)
    return out_chunks[0] if len(out_chunks) == 1 else torch.cat(out_chunks, dim=0)
