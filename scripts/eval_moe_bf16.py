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
import statistics
import time

from bitwise_flashrl_moe.grpo import extract_boxed, math_reward, normalize_answer


def merge_lora_delta(base, lora_A, lora_B, scale: float):
    """W = W_base + (alpha/r) * (B @ A)."""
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


def load_eval_dataset(dataset: str, limit: int) -> list[dict[str, str]]:
    from datasets import load_dataset

    if dataset == "gsm8k":
        ds = load_dataset("openai/gsm8k", "main", split="test")
        rows = []
        for row in ds:
            ans = str(row["answer"]).split("####")[-1].strip()
            rows.append(
                {
                    "prompt": f"Solve step by step and end with \\boxed{{answer}}: {row['question']}",
                    "answer": normalize_answer(ans),
                }
            )
        return rows[:limit] if limit > 0 else rows

    ds = load_dataset("HuggingFaceH4/MATH-500", split="test")
    rows = [
        {
            "prompt": f"Solve step by step and end with \\boxed{{answer}}: {row['problem']}",
            "answer": normalize_answer(str(row["answer"])),
        }
        for row in ds
    ][350:]
    return rows[:limit] if limit > 0 else rows


def evaluate_heldout(llm, eval_rows: list[dict[str, str]], max_tokens: int, seed: int) -> dict:
    from vllm import SamplingParams

    t0 = time.perf_counter()
    prompts = [r["prompt"] for r in eval_rows]
    golds = [r["answer"] for r in eval_rows]
    sp = SamplingParams(temperature=0.0, max_tokens=max_tokens, seed=seed)
    outputs = llm.generate(prompts, sp)
    correct = 0
    boxed = 0
    total_tokens = 0
    for out, gold in zip(outputs, golds):
        seq = out.outputs[0]
        total_tokens += len(seq.token_ids)
        if extract_boxed(seq.text) is not None:
            boxed += 1
        if math_reward(seq.text, gold, format_bonus=0.0) >= 1.0:
            correct += 1
    elapsed = time.perf_counter() - t0
    n = max(len(eval_rows), 1)
    return {
        "num_samples": len(eval_rows),
        "correct": correct,
        "accuracy": correct / n,
        "boxed_frac": boxed / n,
        "total_tokens": total_tokens,
        "eval_sec": elapsed,
        "eval_tok_per_sec": total_tokens / max(elapsed, 1e-6),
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
    attn_rank = int(ckpt["lora_rank"])
    router_rank = int(ckpt["router_lora_rank"])
    weights = []
    for name, base in base_snap.items():
        a_key, b_key, kind = _lora_keys(name)
        rank = router_rank if kind == "router" else attn_rank
        if rank > 0 and a_key in sd and b_key in sd:
            scale = alpha / float(rank)
            merged = merge_lora_delta(base.float(), sd[a_key].float().cpu(), sd[b_key].float().cpu(), scale)
            weights.append((name, merged.to(dtype=base.dtype)))
        else:
            weights.append((name, base))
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

    def _reload(vllm_model):
        vllm_model.load_weights(weights)
        if base_experts is not None:
            exp_rank = int(ckpt.get("expert_lora_rank", 0)) if ckpt is not None else 0
            exp_scale = (2.0 * max(exp_rank, 1)) / float(exp_rank) if exp_rank > 0 else 0.0
            sd = ckpt["state_dict"] if ckpt is not None else {}
            with torch.no_grad():
                for i, (w13_cpu, w2_cpu) in enumerate(base_experts):
                    routed = vllm_model.model.layers[i].mlp.experts.routed_experts
                    dev = routed.w13_weight.device
                    a13_k = f"layers.{i}.expert_lora_A13"
                    b13_k = f"layers.{i}.expert_lora_B13"
                    a2_k = f"layers.{i}.expert_lora_A2"
                    b2_k = f"layers.{i}.expert_lora_B2"
                    if exp_rank > 0 and a13_k in sd and b13_k in sd:
                        w13_g = w13_cpu.to(dev, non_blocking=True)
                        a13 = sd[a13_k].to(dev, dtype=w13_g.dtype, non_blocking=True)
                        b13 = sd[b13_k].to(dev, dtype=w13_g.dtype, non_blocking=True)
                        routed.w13_weight.data.copy_(w13_g + torch.bmm(b13, a13) * exp_scale)
                        del w13_g, a13, b13
                    else:
                        routed.w13_weight.data.copy_(w13_cpu, non_blocking=True)

                    if exp_rank > 0 and a2_k in sd and b2_k in sd:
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
    p.add_argument("--dataset", choices=("math500", "gsm8k"), default="math500")
    p.add_argument("--eval-samples", type=int, default=150)
    p.add_argument("--max-tokens", type=int, default=1024)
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

    eval_rows = load_eval_dataset(args.dataset, args.eval_samples)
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
        if int(meta.get("expert_lora_rank", 0)) > 0:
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

    base_metrics = evaluate_heldout(llm, eval_rows, max_tokens=args.max_tokens, seed=args.seed)
    print(
        f"[eval base] acc={base_metrics['accuracy']:.4f} "
        f"({base_metrics['correct']}/{base_metrics['num_samples']}) "
        f"boxed={base_metrics['boxed_frac']:.3f}",
        flush=True,
    )

    runs: list[dict] = []
    for path in ckpt_paths:
        ckpt = torch.load(path, map_location="cpu", weights_only=False)
        apply_weights(llm, merged_weights_from_ckpt(base_snap, ckpt), base_experts=base_experts, ckpt=ckpt)
        metrics = evaluate_heldout(llm, eval_rows, max_tokens=args.max_tokens, seed=args.seed)
        rec = {
            "path": str(path),
            "mode": ckpt.get("mode"),
            "seed": ckpt.get("seed"),
            "steps": ckpt.get("steps"),
            **metrics,
        }
        runs.append(rec)
        print(
            f"[eval {path.name}] mode={rec['mode']} seed={rec['seed']} "
            f"acc={metrics['accuracy']:.4f} boxed={metrics['boxed_frac']:.3f}",
            flush=True,
        )

    summary = {
        "model": args.model,
        "dataset": args.dataset,
        "precision": "bfloat16",
        "eval_samples": args.eval_samples,
        "max_tokens": args.max_tokens,
        "temperature": 0.0,
        "base": base_metrics,
        "runs": runs,
        "by_mode": aggregate_by_mode(runs),
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps({k: v for k, v in summary.items() if k != "runs"}, indent=2))


if __name__ == "__main__":
    main()
