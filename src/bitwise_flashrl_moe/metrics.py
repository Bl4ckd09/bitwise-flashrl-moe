from __future__ import annotations

from dataclasses import asdict, dataclass
import math
from typing import Sequence


@dataclass(frozen=True)
class MismatchStats:
    num_tokens: int
    bitwise_exact_frac: float
    max_abs_diff: float
    mean_abs_diff: float
    kl_k1: float
    kl_k3: float
    min_is_ratio: float
    max_is_ratio: float

    def to_dict(self) -> dict[str, float | int]:
        return asdict(self)


@dataclass(frozen=True)
class ExpertFlipStats:
    num_slots: int
    top_k: int
    exact_set_match_frac: float
    any_flip_frac: float
    mean_experts_flipped: float
    mean_jaccard: float

    def to_dict(self) -> dict[str, float | int]:
        return asdict(self)


def compute_logprob_mismatch(
    logp_rollout: Sequence[float],
    logp_train: Sequence[float],
    mask: Sequence[bool | int] | None = None,
) -> MismatchStats:
    if len(logp_rollout) != len(logp_train):
        raise ValueError(
            f"Length mismatch: rollout={len(logp_rollout)} vs train={len(logp_train)}"
        )
    if mask is not None and len(mask) != len(logp_rollout):
        raise ValueError(f"Mask length mismatch: mask={len(mask)} vs rollout={len(logp_rollout)}")

    pairs = [
        (float(lr), float(lt))
        for idx, (lr, lt) in enumerate(zip(logp_rollout, logp_train))
        if mask is None or bool(mask[idx])
    ]
    if not pairs:
        raise ValueError("No active tokens after applying mask.")

    n = len(pairs)
    exact = 0
    abs_diffs: list[float] = []
    k1_vals: list[float] = []
    k3_vals: list[float] = []
    ratios: list[float] = []

    for lr, lt in pairs:
        if lr == lt:
            exact += 1
        diff = lt - lr
        abs_diffs.append(abs(diff))
        k1_vals.append(lr - lt)
        ratio = math.exp(max(min(diff, 40.0), -40.0))
        ratios.append(ratio)
        k3_vals.append(ratio - diff - 1.0)

    return MismatchStats(
        num_tokens=n,
        bitwise_exact_frac=exact / n,
        max_abs_diff=max(abs_diffs),
        mean_abs_diff=sum(abs_diffs) / n,
        kl_k1=sum(k1_vals) / n,
        kl_k3=sum(k3_vals) / n,
        min_is_ratio=min(ratios),
        max_is_ratio=max(ratios),
    )


def compute_expert_flip_rate(
    rollout_topk: Sequence[Sequence[int]],
    train_topk: Sequence[Sequence[int]],
) -> ExpertFlipStats:
    """Measure MoE top-k expert routing divergence between rollout and trainer.

    Each element of rollout_topk / train_topk is a sequence of k expert IDs for
    one (layer, token) slot.
    """
    if len(rollout_topk) != len(train_topk):
        raise ValueError(
            f"Slot count mismatch: rollout={len(rollout_topk)} vs train={len(train_topk)}"
        )
    if not rollout_topk:
        raise ValueError("Empty expert routing sequences.")

    n = len(rollout_topk)
    k = len(rollout_topk[0])
    exact_matches = 0
    total_flipped = 0
    total_jaccard = 0.0

    for r_ids, t_ids in zip(rollout_topk, train_topk):
        rs = set(int(x) for x in r_ids)
        ts = set(int(x) for x in t_ids)
        inter = len(rs & ts)
        union = len(rs | ts)
        if rs == ts:
            exact_matches += 1
        total_flipped += max(len(rs), len(ts)) - inter
        total_jaccard += (inter / union) if union > 0 else 1.0

    exact_frac = exact_matches / n
    return ExpertFlipStats(
        num_slots=n,
        top_k=k,
        exact_set_match_frac=exact_frac,
        any_flip_frac=1.0 - exact_frac,
        mean_experts_flipped=total_flipped / n,
        mean_jaccard=total_jaccard / n,
    )
