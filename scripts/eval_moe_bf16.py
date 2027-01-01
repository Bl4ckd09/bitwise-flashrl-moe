#!/usr/bin/env python3
"""Fair BF16 MATH-500 eval of Qwen3-30B-A3B base + LoRA checkpoints via one vLLM load.

Usage:
  python scripts/eval_moe_bf16.py --checkpoint-dir /data/checkpoints
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import re
import statistics
import time

from bitwise_flashrl_moe.generation import checked_generate
from bitwise_flashrl_moe.grpo import extract_boxed, extract_last_boxed, math_answers_equiv, normalize_answer

EVAL_DATASETS = ("math500", "gsm8k", "aime24", "aime25", "amc23", "olympiadbench")
_PROMPT_PREFIX = "Solve step by step and end with \\boxed{answer}: "


def _check_pair(base, a, b, rank, name, *, expert=False):
    """Require B @ A to match every base dimension without broadcasting."""
    import torch

    ndim = 3 if expert else 2
    if not all(isinstance(t, torch.Tensor) and t.ndim == ndim for t in (base, a, b)):
        raise ValueError(f"Missing or invalid LoRA tensors for {name}")
    if rank is None:
        rank = a.shape[-2]
    *batch, rows, cols = base.shape
    if (
        min(rows, cols, rank, *batch) <= 0
        or a.shape != (*batch, rank, cols)
        or b.shape != (*batch, rows, rank)
    ):
        raise ValueError(
            f"Incompatible LoRA dimensions for {name}: rank={rank}, "
            f"base={tuple(base.shape)}, A={tuple(a.shape)}, B={tuple(b.shape)}"
        )


def _rank(ckpt, key):
    rank = ckpt.get(key, 0 if key == "expert_lora_rank" else None)
    if type(rank) is not int or rank < 0:
        raise ValueError(f"Invalid {key}: {rank!r}")
    return rank


def merge_lora_delta(base, lora_A, lora_B, scale: float):
    """W = W_base + (alpha/r) * (B @ A)."""
    _check_pair(base, lora_A, lora_B, None, "linear")
    return base + (lora_B @ lora_A) * scale


def aggregate_by_mode(records: list[dict]) -> dict[str, dict]:
    """Per-mode mean and sample std of accuracy / boxed_frac across seeds."""
    grouped: dict[str, list[dict]] = {}
    for rec in records:
        grouped.setdefault(str(rec["mode"]), []).append(rec)
    out: dict[str, dict] = {}
    for mode, rows in grouped.items():
        acc = [float(r["accuracy"]) for r in rows]
        boxed = [float(r["boxed_frac"]) for r in rows]
        out[mode] = {
            "n_seeds": len(rows),
            "seeds": [r.get("seed") for r in rows],
            "accuracy_mean": sum(acc) / len(acc),
            "accuracy_std": statistics.stdev(acc) if len(acc) >= 2 else 0.0,
            "boxed_frac_mean": sum(boxed) / len(boxed),
            "boxed_frac_std": statistics.stdev(boxed) if len(boxed) >= 2 else 0.0,
        }
    return out


def _eval_row(problem: str, answer: str) -> dict[str, str]:
    return {
        "prompt": f"{_PROMPT_PREFIX}{problem}",
        "answer": str(answer),
        "problem": str(problem),
    }


def load_eval_dataset(dataset: str, limit: int) -> list[dict[str, str]]:
    from datasets import load_dataset

    if dataset == "gsm8k":
        ds = load_dataset("openai/gsm8k", "main", split="test")
        rows = []
        for row in ds:
            ans = str(row["answer"]).split("####")[-1].strip()
            rec = _eval_row(str(row["question"]), normalize_answer(ans))
            rows.append(rec)
        return rows[:limit] if limit > 0 else rows

    if dataset == "aime24":
        ds = load_dataset("HuggingFaceH4/aime_2024", split="train")
        rows = [_eval_row(str(row["problem"]), str(row["answer"])) for row in ds]
        return rows[:limit] if limit > 0 else rows

    if dataset == "aime25":
        try:
            ds = load_dataset("math-ai/aime25", split="test")
        except Exception:
            ds = load_dataset("yentinglin/aime_2025", split="train")
        rows = [
            _eval_row(str(row.get("problem") or row.get("question")), str(row["answer"]))
            for row in ds
        ]
        return rows[:limit] if limit > 0 else rows

    if dataset == "amc23":
        ds = load_dataset("math-ai/amc23", split="test")
        rows = [
            _eval_row(str(row.get("question") or row.get("problem")), str(row["answer"]))
            for row in ds
        ]
        return rows[:limit] if limit > 0 else rows

    if dataset == "olympiadbench":
        ds = load_dataset("Hothan/OlympiadBench", "OE_TO_maths_en_COMP", split="train")
        rows = []
        for row in ds:
            fa = row.get("final_answer")
            if not (isinstance(fa, (list, tuple)) and len(fa) == 1):
                continue
            rows.append(_eval_row(str(row["question"]), str(fa[0])))
        return rows[:limit] if limit > 0 else rows

    if dataset != "math500":
        raise ValueError(f"unknown dataset {dataset!r}; expected one of {EVAL_DATASETS}")

    ds = load_dataset("HuggingFaceH4/MATH-500", split="test")
    rows = [
        _eval_row(str(row["problem"]), normalize_answer(str(row["answer"])))
        for row in ds
    ][350:]
    return rows[:limit] if limit > 0 else rows


def load_math500_train_problems() -> list[str]:
    from datasets import load_dataset

    ds = load_dataset("HuggingFaceH4/MATH-500", split="test")
    return [str(row["problem"]) for row in list(ds)[:350]]


def _norm_problem_text(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", "", str(text).lower())


def _row_problem(row: dict) -> str:
    if row.get("problem"):
        return str(row["problem"])
    prompt = str(row.get("prompt", ""))
    return prompt[len(_PROMPT_PREFIX) :] if prompt.startswith(_PROMPT_PREFIX) else prompt


def count_problem_overlap(eval_rows, train_problems) -> dict:
    train_keys = {_norm_problem_text(p) for p in train_problems}
    train_keys.discard("")
    n_overlap = sum(1 for r in eval_rows if _norm_problem_text(_row_problem(r)) in train_keys)
    return {"n_overlap": n_overlap, "n_eval": len(eval_rows), "n_train": len(list(train_problems))}


def compute_paired_delta(base_correct: list[bool], cand_correct: list[bool]) -> dict:
    wins = losses = both_correct = both_wrong = 0
    for b, c in zip(base_correct, cand_correct):
        if b and c:
            both_correct += 1
        elif (not b) and (not c):
            both_wrong += 1
        elif c and not b:
            wins += 1
        else:
            losses += 1
    n = max(len(base_correct), 1)
    delta_correct = int(sum(cand_correct) - sum(base_correct))
    return {
        "delta_correct": delta_correct,
        "delta_accuracy": delta_correct / n,
        "wins": wins,
        "losses": losses,
        "both_correct": both_correct,
        "both_wrong": both_wrong,
    }


def _public_metrics(metrics: dict) -> dict:
    return {k: v for k, v in metrics.items() if k != "per_item_correct"}


def evaluate_heldout(llm, eval_rows: list[dict[str, str]], max_tokens: int, seed: int) -> dict:
    from vllm import SamplingParams

    t0 = time.perf_counter()
    prompts = [r["prompt"] for r in eval_rows]
    golds = [r["answer"] for r in eval_rows]
    sp = SamplingParams(n=1, temperature=0.0, max_tokens=max_tokens, seed=seed)
    outputs = checked_generate(llm, prompts, sp)
    correct = 0
    boxed = 0
    truncated_count = 0
    total_tokens = 0
    per_item_correct: list[bool] = []
    for out, gold in zip(outputs, golds, strict=True):
        seq = out.outputs[0]
        ntok = len(seq.token_ids)
        total_tokens += ntok
        if ntok >= max_tokens:
            truncated_count += 1
        pred = extract_boxed(seq.text)
        if extract_last_boxed(seq.text):
            boxed += 1
        ok = math_answers_equiv(pred, gold)
        per_item_correct.append(ok)
        if ok:
            correct += 1
    elapsed = time.perf_counter() - t0
    n = max(len(eval_rows), 1)
    return {
        "num_samples": len(eval_rows),
        "correct": correct,
        "accuracy": correct / n,
        "boxed_frac": boxed / n,
        "truncated_count": truncated_count,
        "truncated_frac": truncated_count / n,
        "total_tokens": total_tokens,
        "avg_tokens": total_tokens / n,
        "tokens_per_correct": (total_tokens / correct) if correct > 0 else None,
        "eval_sec": elapsed,
        "eval_tok_per_sec": total_tokens / max(elapsed, 1e-6),
        "per_item_correct": per_item_correct,
    }


def _hf_linear(weight, out_features: int, in_features: int):
    shape = tuple(weight.shape)
    if shape == (out_features, in_features):
        return weight
    if shape == (in_features, out_features):
        return weight.t().contiguous()
    return weight


def snapshot_base_weights(vllm_model) -> dict:
    """CPU snapshot of HF-named BF16 q/k/v/o/gate weights (~1.6 GB)."""
    snap = {}
    hidden = int(min(vllm_model.model.layers[0].self_attn.qkv_proj.weight.shape))
    for i, layer in enumerate(vllm_model.model.layers):
        attn = layer.self_attn
        qkv = attn.qkv_proj.weight.detach()
        q_size = int(getattr(attn, "q_size", 0) or 0)
        kv_size = int(getattr(attn, "kv_size", 0) or 0)
        if q_size <= 0 or kv_size <= 0:
            total = int(qkv.shape[0] if qkv.shape[0] != hidden else qkv.shape[1])
            # ponytail: assume GQA q = 8 * kv when attrs missing; Qwen3-30B-A3B is 32/4 heads.
            kv_size = total // 10
            q_size = total - 2 * kv_size
        total = q_size + 2 * kv_size
        if qkv.shape[0] == total:
            q, k, v = qkv.split([q_size, kv_size, kv_size], dim=0)
        elif qkv.shape[1] == total:
            q, k, v = (t.t().contiguous() for t in qkv.split([q_size, kv_size, kv_size], dim=1))
        else:
            raise ValueError(f"layer {i} qkv_proj.weight shape {tuple(qkv.shape)} incompatible with q={q_size} kv={kv_size}")
        p = f"model.layers.{i}"
        snap[f"{p}.self_attn.q_proj.weight"] = q.cpu().contiguous().clone()
        snap[f"{p}.self_attn.k_proj.weight"] = k.cpu().contiguous().clone()
        snap[f"{p}.self_attn.v_proj.weight"] = v.cpu().contiguous().clone()
        o_w = attn.o_proj.weight.detach()
        snap[f"{p}.self_attn.o_proj.weight"] = _hf_linear(o_w, hidden, q_size).cpu().contiguous().clone()
        gate_w = layer.mlp.gate.weight.detach()
        n_exp = int(gate_w.shape[0] if gate_w.shape[-1] == hidden else gate_w.shape[-1])
        snap[f"{p}.mlp.gate.weight"] = _hf_linear(gate_w, n_exp, hidden).cpu().contiguous().clone()
    return snap


def _lora_keys(hf_name: str) -> tuple[str, str, str]:
    # model.layers.{i}.self_attn.q_proj.weight -> layers.{i}.q_proj.lora_{A,B}
    parts = hf_name.split(".")
    layer = parts[2]
    if hf_name.endswith("mlp.gate.weight"):
        stem = f"layers.{layer}.gate"
        return f"{stem}.lora_A", f"{stem}.lora_B", "router"
    proj = parts[4]  # q_proj / k_proj / v_proj / o_proj
    stem = f"layers.{layer}.{proj}"
    return f"{stem}.lora_A", f"{stem}.lora_B", "attn"


def merged_weights_from_ckpt(base_snap: dict, ckpt: dict) -> list[tuple[str, object]]:
    sd = ckpt["state_dict"]
    alpha = float(ckpt["lora_alpha"])
    ranks = {"attn": _rank(ckpt, "lora_rank"), "router": _rank(ckpt, "router_lora_rank")}
    unmatched = {kind for kind, rank in ranks.items() if rank}
    expected = set()
    weights = []
    for name, base in base_snap.items():
        a_key, b_key, kind = _lora_keys(name)
        rank = ranks[kind]
        if rank > 0:
            _check_pair(base, sd.get(a_key), sd.get(b_key), rank, name)
            unmatched.discard(kind)
            expected.update((a_key, b_key))
            scale = alpha / float(rank)
            merged = merge_lora_delta(base.float(), sd[a_key].float().cpu(), sd[b_key].float().cpu(), scale)
            weights.append((name, merged.to(dtype=base.dtype)))
        else:
            weights.append((name, base))
    if unmatched:
        raise ValueError(f"No base weights for enabled LoRA targets: {sorted(unmatched)}")
    unexpected = {k for k in sd if ".expert_lora_" not in k} - expected
    if unexpected:
        raise ValueError(f"Unexpected LoRA tensor: {min(unexpected)}")
    return weights


def snapshot_base_experts(vllm_model) -> list[tuple[object, object]]:
    """CPU snapshot of base BF16 routed_experts (w13_weight, w2_weight) per layer."""
    snaps = []
    for layer in vllm_model.model.layers:
        routed = layer.mlp.experts.routed_experts
        snaps.append(
            (
                routed.w13_weight.detach().cpu().contiguous().clone(),
                routed.w2_weight.detach().cpu().contiguous().clone(),
            )
        )
    return snaps


def apply_weights(llm, weights: list[tuple[str, object]], base_experts=None, ckpt: dict | None = None) -> None:
    import torch

    # Check both expert projections in all layers before even loading attention.
    exp_rank = _rank(ckpt, "expert_lora_rank") if ckpt is not None else 0
    sd = ckpt["state_dict"] if ckpt is not None else {}
    expected = set()
    if exp_rank:
        if not base_experts:
            raise ValueError("Missing base expert snapshot")
        for i, (w13, w2) in enumerate(base_experts):
            for suffix, base in (("13", w13), ("2", w2)):
                stem = f"layers.{i}.expert_lora_"
                a, b = stem + "A" + suffix, stem + "B" + suffix
                _check_pair(base, sd.get(a), sd.get(b), exp_rank, a, expert=True)
                expected.update((a, b))
    unexpected = {k for k in sd if ".expert_lora_" in k} - expected
    if unexpected:
        raise ValueError(f"Unexpected expert tensor: {min(unexpected)}")

    def _reload(vllm_model):
        vllm_model.load_weights(weights)
        if base_experts is not None:
            exp_scale = (2.0 * max(exp_rank, 1)) / float(exp_rank) if exp_rank > 0 else 0.0
            with torch.no_grad():
                for i, (w13_cpu, w2_cpu) in enumerate(base_experts):
                    routed = vllm_model.model.layers[i].mlp.experts.routed_experts
                    dev = routed.w13_weight.device
                    a13_k = f"layers.{i}.expert_lora_A13"
                    b13_k = f"layers.{i}.expert_lora_B13"
                    a2_k = f"layers.{i}.expert_lora_A2"
                    b2_k = f"layers.{i}.expert_lora_B2"
                    if exp_rank > 0:
                        w13_g = w13_cpu.to(dev, non_blocking=True)
                        a13 = sd[a13_k].to(dev, dtype=w13_g.dtype, non_blocking=True)
                        b13 = sd[b13_k].to(dev, dtype=w13_g.dtype, non_blocking=True)
                        routed.w13_weight.data.copy_(w13_g + torch.bmm(b13, a13) * exp_scale)
                        del w13_g, a13, b13
                    else:
                        routed.w13_weight.data.copy_(w13_cpu, non_blocking=True)

                    if exp_rank > 0:
                        w2_g = w2_cpu.to(dev, non_blocking=True)
                        a2 = sd[a2_k].to(dev, dtype=w2_g.dtype, non_blocking=True)
                        b2 = sd[b2_k].to(dev, dtype=w2_g.dtype, non_blocking=True)
                        routed.w2_weight.data.copy_(w2_g + torch.bmm(b2, a2) * exp_scale)
                        del w2_g, a2, b2
                    else:
                        routed.w2_weight.data.copy_(w2_cpu, non_blocking=True)

    llm.apply_model(_reload)
    llm.reset_prefix_cache()


def collect_checkpoints(checkpoint_dir: Path | None, checkpoints: list[Path] | None) -> list[Path]:
    paths: list[Path] = []
    if checkpoint_dir is not None:
        paths.extend(sorted(checkpoint_dir.glob("*.pt")))
    if checkpoints:
        paths.extend(checkpoints)
    seen: set[Path] = set()
    out: list[Path] = []
    for p in paths:
        rp = p.resolve()
        if rp not in seen:
            seen.add(rp)
            out.append(p)
    return out


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", default="Qwen/Qwen3-30B-A3B")
    p.add_argument("--checkpoint-dir", type=Path, default=None)
    p.add_argument("--checkpoints", type=Path, nargs="*", default=None)
    p.add_argument("--dataset", choices=EVAL_DATASETS, default="math500")
    p.add_argument("--datasets", default="", help="Comma-separated dataset names")
    p.add_argument("--eval-samples", type=int, default=150)
    p.add_argument("--max-tokens", type=int, default=1024)
    p.add_argument("--max-tokens-list", default="", help="Comma-separated token caps")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--gpu-mem-util", type=float, default=0.90)
    p.add_argument("--out", type=Path, default=Path("results/eval_bf16_math500_summary.json"))
    return p.parse_args()


def main() -> None:
    args = parse_args()
    os.environ["VLLM_ENABLE_V1_MULTIPROCESSING"] = "0"
    os.environ["VLLM_BATCH_INVARIANT"] = "1"

    import torch
    from vllm import LLM
    from vllm.model_executor.determinism.batch_invariant import init_batch_invariance

    datasets = [s.strip() for s in args.datasets.split(",") if s.strip()] or [args.dataset]
    unknown = [ds for ds in datasets if ds not in EVAL_DATASETS]
    if unknown:
        raise SystemExit(f"unknown --datasets entries: {unknown}; expected {EVAL_DATASETS}")
    max_tokens_list = (
        [int(s.strip()) for s in args.max_tokens_list.split(",") if s.strip()]
        or [args.max_tokens]
    )
    loaded = {ds: load_eval_dataset(ds, args.eval_samples) for ds in datasets}
    train_problems = load_math500_train_problems()
    overlap = {ds: count_problem_overlap(loaded[ds], train_problems) for ds in datasets}
    ckpt_paths = collect_checkpoints(args.checkpoint_dir, args.checkpoints)

    llm = LLM(
        model=args.model,
        dtype="bfloat16",
        seed=args.seed,
        gpu_memory_utilization=args.gpu_mem_util,
    )
    init_batch_invariance()

    has_expert_lora = False
    for path in ckpt_paths:
        meta = torch.load(path, map_location="cpu", weights_only=False)
        if _rank(meta, "expert_lora_rank") > 0:
            has_expert_lora = True
            break

    holder: dict = {}

    def _snap(vllm_model):
        holder["base"] = snapshot_base_weights(vllm_model)
        if has_expert_lora:
            holder["base_experts"] = snapshot_base_experts(vllm_model)

    llm.apply_model(_snap)
    base_snap = holder["base"]
    base_experts = holder.get("base_experts")

    matrix: dict[str, dict] = {}
    base_items: dict[str, list[bool]] = {}
    for ds in datasets:
        for mt in max_tokens_list:
            key = f"{ds}_t{mt}"
            base_metrics = evaluate_heldout(llm, loaded[ds], max_tokens=mt, seed=args.seed)
            base_items[key] = list(base_metrics["per_item_correct"])
            matrix[key] = {
                "base": _public_metrics(base_metrics),
                "runs": [],
                "overlap_with_math500_train": overlap[ds],
                "by_mode": {},
            }
            print(
                f"[eval base {key}] acc={base_metrics['accuracy']:.4f} "
                f"({base_metrics['correct']}/{base_metrics['num_samples']}) "
                f"boxed={base_metrics['boxed_frac']:.3f}",
                flush=True,
            )

    for path in ckpt_paths:
        ckpt = torch.load(path, map_location="cpu", weights_only=False)
        apply_weights(llm, merged_weights_from_ckpt(base_snap, ckpt), base_experts=base_experts, ckpt=ckpt)
        for ds in datasets:
            for mt in max_tokens_list:
                key = f"{ds}_t{mt}"
                metrics = evaluate_heldout(llm, loaded[ds], max_tokens=mt, seed=args.seed)
                rec = {
                    "path": str(path),
                    "mode": ckpt.get("mode"),
                    "seed": ckpt.get("seed"),
                    "steps": ckpt.get("steps"),
                    **_public_metrics(metrics),
                    "paired_vs_base": compute_paired_delta(
                        base_items[key], metrics["per_item_correct"]
                    ),
                }
                matrix[key]["runs"].append(rec)
                print(
                    f"[eval {path.name} {key}] mode={rec['mode']} seed={rec['seed']} "
                    f"acc={metrics['accuracy']:.4f} boxed={metrics['boxed_frac']:.3f}",
                    flush=True,
                )

    for key, cell in matrix.items():
        cell["by_mode"] = aggregate_by_mode(cell["runs"])

    single = len(datasets) == 1 and len(max_tokens_list) == 1
    if single:
        key = f"{datasets[0]}_t{max_tokens_list[0]}"
        summary = {
            "model": args.model,
            "dataset": datasets[0],
            "precision": "bfloat16",
            "eval_samples": args.eval_samples,
            "max_tokens": max_tokens_list[0],
            "temperature": 0.0,
            "base": matrix[key]["base"],
            "runs": matrix[key]["runs"],
            "by_mode": matrix[key]["by_mode"],
            "matrix": matrix,
        }
    else:
        summary = {
            "model": args.model,
            "datasets": datasets,
            "precision": "bfloat16",
            "eval_samples": args.eval_samples,
            "max_tokens_list": max_tokens_list,
            "temperature": 0.0,
            "matrix": matrix,
        }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps({k: v for k, v in summary.items() if k != "runs"}, indent=2))


if __name__ == "__main__":
    main()
