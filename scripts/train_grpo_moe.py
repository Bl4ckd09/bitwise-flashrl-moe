#!/usr/bin/env python3
"""Single-H200 LoRA GRPO on Qwen3-30B-A3B: Bitwise KL=0, FP8, FlashRL TIS, Routing Replay.

Usage:
  python scripts/train_grpo_moe.py --mode bitwise --steps 3
  python scripts/train_grpo_moe.py --mode fp8_tis --steps 3 --tis-clip 2.0
  python scripts/train_grpo_moe.py --mode fp8_rr --steps 3
"""

from __future__ import annotations

import argparse
import gc
import json
import os
from pathlib import Path
import random
import time

from bitwise_flashrl_moe.generation import checked_generate
from bitwise_flashrl_moe.grpo import (
    chunked_lm_head_logprobs,
    compute_group_advantages,
    extract_boxed,
    filter_active_prompt_groups,
    grpo_tis_loss_torch,
    gspo_loss_torch,
    math_reward,
    normalize_answer,
    ppo_loss_torch,
    should_stop_ppo_epochs,
)
from bitwise_flashrl_moe.metrics import compute_expert_flip_rate, compute_logprob_mismatch

FP8_MODES = ("fp8_no_tis", "fp8_tis", "fp8_rr", "fp8_gspo", "bitwise_fp8")
ATTN_FP8_SUFFIXES = ("self_attn.qkv_proj", "self_attn.o_proj", "mlp.gate")


def configure_env(mode: str) -> dict[str, str]:
    applied: dict[str, str] = {"VLLM_ENABLE_V1_MULTIPROCESSING": "0"}
    if mode in ("bitwise", "bitwise_fp8"):
        applied["VLLM_BATCH_INVARIANT"] = "1"
    for k, v in applied.items():
        os.environ[k] = v
    return applied


def mode_tis_clip(mode: str, tis_clip: float) -> float | None:
    if mode in ("bitwise", "bitwise_fp8", "fp8_no_tis"):
        return None
    return tis_clip if tis_clip > 0 else 2.0


def load_math_dataset(
    prompts_path: Path | None,
    seed: int,
    split: str = "train",
    limit: int = 0,
) -> list[dict[str, str]]:
    if prompts_path is not None:
        items = json.loads(prompts_path.read_text())
        return [{"prompt": x["prompt"], "answer": str(x["answer"])} for x in items]

    from datasets import load_dataset

    ds = load_dataset("HuggingFaceH4/MATH-500", split="test")
    all_rows = [
        {
            "prompt": f"Solve step by step and end with \\boxed{{answer}}: {row['problem']}",
            "answer": normalize_answer(str(row["answer"])),
        }
        for row in ds
    ]
    # Deterministic 350 train / 150 held-out test split of MATH-500
    if split == "test":
        rows = all_rows[350:]
    else:
        rows = list(all_rows[:350])
        rng = random.Random(seed)
        rng.shuffle(rows)
    return rows[:limit] if limit > 0 else rows


def evaluate_heldout(llm, eval_rows: list[dict[str, str]], max_tokens: int, seed: int) -> dict:
    from vllm import SamplingParams

    t0 = time.perf_counter()
    prompts = [r["prompt"] for r in eval_rows]
    golds = [r["answer"] for r in eval_rows]
    sp = SamplingParams(n=1, temperature=0.0, max_tokens=max_tokens, seed=seed)
    outputs = checked_generate(llm, prompts, sp)
    correct = 0
    boxed = 0
    total_tokens = 0
    for out, gold in zip(outputs, golds, strict=True):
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


def _move_optimizer(optimizer, device) -> None:
    for state in optimizer.state.values():
        for k, v in list(state.items()):
            if hasattr(v, "to"):
                state[k] = v.to(device)


def _offload_trainer(trainer, optimizer) -> None:
    import torch

    trainer.to("cpu")
    _move_optimizer(optimizer, "cpu")
    gc.collect()
    torch.cuda.empty_cache()


def _reload_trainer(trainer, optimizer) -> None:
    trainer.to("cuda")
    _move_optimizer(optimizer, "cuda")


def _as_routing_tensor(routed_experts, seq_len: int, device):
    import torch

    if routed_experts is None:
        return None
    t = torch.as_tensor(routed_experts, device=device)
    if t.ndim != 3:
        return None
    if t.shape[0] > seq_len:
        t = t[:seq_len]
    return t


def _expert_flip_gen(re_arr, train_routing: list[list[list[int]]], prompt_len: int) -> dict | None:
    if re_arr is None or getattr(re_arr, "ndim", 0) != 3 or not train_routing:
        return None
    num_layers = min(int(re_arr.shape[1]), len(train_routing))
    gen_r: list[list[int]] = []
    gen_t: list[list[int]] = []
    seq_t = int(re_arr.shape[0])
    for lidx in range(num_layers):
        t_common = min(seq_t, len(train_routing[lidx]))
        if t_common <= prompt_len:
            continue
        gen_r.extend(re_arr[prompt_len:t_common, lidx, :].tolist())
        gen_t.extend(train_routing[lidx][prompt_len:t_common])
    if not gen_r:
        return None
    stats = compute_expert_flip_rate(gen_r, gen_t)
    return {
        "any_flip_frac": stats.any_flip_frac,
        "mean_experts_flipped": stats.mean_experts_flipped,
        "num_layers": num_layers,
    }


def _mean_expert_flip_rate(step_records: list[dict]) -> float | None:
    """Mean over measured steps; None when no step measured expert flips."""
    rates = [r["expert_flip_rate"]["any_flip_frac"] for r in step_records]
    measured = [x for x in rates if x is not None]
    return sum(measured) / len(measured) if measured else None


def _sample_device_used_gib() -> tuple[float, float]:
    """Return device-wide (used, total) memory in GiB, including vLLM allocations."""
    import torch

    if not torch.cuda.is_available():
        return 0.0, 0.0
    free, total = torch.cuda.mem_get_info()
    return (total - free) / (1024**3), total / (1024**3)


def sync_lora_to_vllm(llm, weights: list[tuple[str, object]], is_fp8: bool, trainer=None) -> float:
    """Sync LoRA-merged BF16 attention/gate (and optional expert w13/w2) weights into vLLM."""
    import torch

    t0 = time.perf_counter()

    def _reload(vllm_model):
        fp8_modules = []
        if is_fp8:
            # ONLY swap fused attention/gate linears via load_weights; experts sync in-place below.
            for name, module in vllm_model.named_modules():
                if not name.endswith(ATTN_FP8_SUFFIXES):
                    continue
                w = getattr(module, "weight", None)
                if w is None or w.dtype != torch.float8_e4m3fn:
                    continue
                orig_buf = w.data
                out_dim = getattr(module, "output_size_per_partition", orig_buf.shape[1])
                in_dim = getattr(module, "input_size_per_partition", orig_buf.shape[0])
                fp8_modules.append((module, orig_buf))
                w.data = torch.empty((out_dim, in_dim), dtype=torch.bfloat16, device=orig_buf.device)

        vllm_model.load_weights(weights)

        if is_fp8 and fp8_modules:
            fp8_max = torch.finfo(torch.float8_e4m3fn).max
            for module, orig_buf in fp8_modules:
                bf16_w = module.weight.data
                scale = (bf16_w.abs().max().float() / fp8_max).clamp(min=1e-12)
                q_out_in = (bf16_w.float() / scale).clamp(-fp8_max, fp8_max).to(torch.float8_e4m3fn)
                orig_buf.copy_(q_out_in.t())
                module.weight.data = orig_buf
                ws = getattr(module, "weight_scale", None)
                if ws is not None:
                    ws.data.fill_(scale.to(ws.dtype))

        # Layer-by-layer in-place MoE expert sync (1.2 GB peak GPU temp) when expert LoRA is active.
        if trainer is not None and getattr(trainer, "expert_lora_rank", 0) > 0:
            fp8_max = torch.finfo(torch.float8_e4m3fn).max
            with torch.no_grad():
                # Double-buffered H2D prefetch of CPU-resident base experts on a side stream.
                copy_stream = None
                slots: tuple[dict, dict] = ({}, {})
                slot_free = [None, None]

                def _prefetch(idx, dev):
                    s = idx % 2
                    with torch.cuda.stream(copy_stream):
                        if slot_free[s] is not None:
                            copy_stream.wait_event(slot_free[s])
                        for k, v in trainer.layers[idx].__dict__["_base_fp8_experts_cpu"].items():
                            if k not in slots[s]:
                                slots[s][k] = torch.empty_like(v, device=dev)
                            slots[s][k].copy_(v, non_blocking=True)

                for i, t_layer in enumerate(trainer.layers):
                    routed = vllm_model.model.layers[i].mlp.experts.routed_experts
                    dev = routed.w13_weight.device
                    scale_l = t_layer.expert_lora_scale
                    base = t_layer.__dict__.get("_base_fp8_experts_gpu")
                    if base is None:
                        base = t_layer.__dict__.get("_base_fp8_experts_cpu")
                        if base is not None and dev.type == "cuda":
                            if copy_stream is None:
                                copy_stream = torch.cuda.Stream(device=dev)
                                _prefetch(i, dev)
                            base = slots[i % 2]
                            torch.cuda.current_stream(dev).wait_stream(copy_stream)
                            if i + 1 < len(trainer.layers):
                                _prefetch(i + 1, dev)
                    if base is not None:
                        w13_s = base["w13_scale"]
                        if w13_s.ndim == 1:
                            w13_s = w13_s.view(-1, 1, 1)
                        w13_base = base["w13"].to(torch.bfloat16) * w13_s.to(torch.bfloat16)
                        w2_s = base["w2_scale"]
                        if w2_s.ndim == 1:
                            w2_s = w2_s.view(-1, 1, 1)
                        w2_base = base["w2"].to(torch.bfloat16) * w2_s.to(torch.bfloat16)
                        del w13_s, w2_s
                        if copy_stream is not None:
                            slot_free[i % 2] = torch.cuda.current_stream(dev).record_event()
                    else:
                        w13_base = t_layer.w13.to(dev, non_blocking=True)
                        w2_base = t_layer.w2.to(dev, non_blocking=True)

                    a13 = t_layer.expert_lora_A13.to(dev, non_blocking=True)
                    b13 = t_layer.expert_lora_B13.to(dev, non_blocking=True)
                    w13_eff = w13_base + torch.bmm(b13, a13) * scale_l
                    del w13_base, a13, b13

                    a2 = t_layer.expert_lora_A2.to(dev, non_blocking=True)
                    b2 = t_layer.expert_lora_B2.to(dev, non_blocking=True)
                    w2_eff = w2_base + torch.bmm(b2, a2) * scale_l
                    del w2_base, a2, b2

                    if is_fp8 and routed.w13_weight.dtype == torch.float8_e4m3fn:
                        s13 = (w13_eff.abs().amax(dim=(1, 2)).float() / fp8_max).clamp(min=1e-12)
                        q13 = (w13_eff.float() / s13[:, None, None]).clamp(-fp8_max, fp8_max).to(torch.float8_e4m3fn)
                        routed.w13_weight.data.copy_(q13)
                        routed.w13_weight_scale.data.copy_(s13.to(routed.w13_weight_scale.dtype))

                        s2 = (w2_eff.abs().amax(dim=(1, 2)).float() / fp8_max).clamp(min=1e-12)
                        q2 = (w2_eff.float() / s2[:, None, None]).clamp(-fp8_max, fp8_max).to(torch.float8_e4m3fn)
                        routed.w2_weight.data.copy_(q2)
                        routed.w2_weight_scale.data.copy_(s2.to(routed.w2_weight_scale.dtype))
                        del s13, q13, s2, q2
                    else:
                        routed.w13_weight.data.copy_(w13_eff)
                        routed.w2_weight.data.copy_(w2_eff)
                    del w13_eff, w2_eff
                if copy_stream is not None:
                    # Slots were allocated on copy_stream; keep them until compute has read them.
                    copy_stream.wait_stream(torch.cuda.current_stream(dev))

    llm.apply_model(_reload)
    if getattr(llm.llm_engine.vllm_config.cache_config, "enable_prefix_caching", False):
        llm.reset_prefix_cache()
    return time.perf_counter() - t0


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", default="Qwen/Qwen3-30B-A3B")
    p.add_argument(
        "--mode",
        choices=("bitwise", "bitwise_fp8", "fp8_no_tis", "fp8_tis", "fp8_rr", "fp8_gspo"),
        default="bitwise",
    )
    p.add_argument("--prompts", type=Path, default=None, help="Optional local JSON prompts file.")
    p.add_argument("--steps", type=int, default=3)
    p.add_argument("--prompts-per-step", type=int, default=2)
    p.add_argument("--group-size", type=int, default=4)
    p.add_argument("--max-tokens", type=int, default=256)
    p.add_argument("--temperature", type=float, default=0.8)
    p.add_argument("--lr", type=float, default=2e-5)
    p.add_argument("--lora-rank", type=int, default=32)
    p.add_argument("--lora-alpha", type=int, default=64)
    p.add_argument("--router-lora-rank", type=int, default=8)
    p.add_argument("--expert-lora-rank", type=int, default=0)
    p.add_argument(
        "--gpu-base-fp8-experts",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Keep immutable FP8 expert base snapshots on GPU (~27 GiB extra on H200) for zero host round-trip sync.",
    )
    p.add_argument("--tis-clip", type=float, default=2.0)
    p.add_argument("--loss-type", choices=("grpo", "dr_grpo", "gspo", "ppo"), default="grpo")
    p.add_argument("--ppo-epochs", type=int, default=1)
    p.add_argument("--gspo-clip-eps", type=float, default=0.1)
    p.add_argument(
        "--adaptive-ppo-epochs",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Early-stop PPO/GSPO mini-epochs when clip_frac or mean |log ratio| hits threshold.",
    )
    p.add_argument("--max-clip-frac", type=float, default=0.25)
    p.add_argument("--target-kl", type=float, default=0.02)
    p.add_argument("--format-bonus", type=float, default=0.1)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--gpu-mem-util", type=float, default=0.85)
    p.add_argument("--max-model-len", type=int, default=0, help="vLLM max_model_len when > 0.")
    p.add_argument("--eval-samples", type=int, default=0)
    p.add_argument("--pack-batch", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--pack-max-tokens", type=int, default=8192)
    p.add_argument(
        "--audit-expert-flips",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Capture vLLM routed experts to measure expert flips without routing replay.",
    )
    p.add_argument("--zero-copy", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument(
        "--lm-head-chunk-size",
        type=int,
        default=1024,
        help="Chunk size (tokens) for checkpointed lm_head + log_softmax (0 disables chunking).",
    )
    p.add_argument(
        "--dapo-dynamic-sampling",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Oversample prompts and filter zero-variance groups (DAPO dynamic sampling).",
    )
    p.add_argument("--dapo-oversample-factor", type=float, default=1.5)
    p.add_argument(
        "--dapo-oversample-prompts",
        type=int,
        default=0,
        help="Exact single-shot prompt draw count for DAPO when > 0 (overrides --dapo-oversample-factor).",
    )
    p.add_argument("--dapo-max-resample-rounds", type=int, default=1)
    p.add_argument("--out-dir", type=Path, default=Path("results"))
    p.add_argument("--save-lora-path", type=Path, default=None)
    return p.parse_args()


def main() -> None:
    args = parse_args()
    applied_env = configure_env(args.mode)
    tis_clip = mode_tis_clip(args.mode, args.tis_clip)
    is_fp8 = args.mode in FP8_MODES
    use_rr = args.mode == "fp8_rr"
    use_route_capture = use_rr or args.audit_expert_flips

    import torch
    import torch.nn.functional as F
    from transformers import AutoModelForCausalLM
    from vllm import LLM, SamplingParams

    from bitwise_flashrl_moe.bitwise_qwen3_moe import BitwiseQwen3MoEForCausalLM

    torch.manual_seed(args.seed)
    data = load_math_dataset(args.prompts, args.seed, split="train")

    use_zero_copy = bool(
        args.zero_copy
        and (args.mode == "bitwise_fp8" or (args.mode == "bitwise" and args.expert_lora_rank == 0))
    )
    use_coresident_fp8 = bool(args.zero_copy and is_fp8 and not use_zero_copy)
    use_sleep_offload = not (use_zero_copy or use_coresident_fp8)

    if use_zero_copy:
        gpu_cap = 0.50 if (args.gpu_base_fp8_experts and args.expert_lora_rank > 0) else 0.72
        gpu_util = min(args.gpu_mem_util, gpu_cap)
    elif use_coresident_fp8:
        gpu_util = min(args.gpu_mem_util, 0.34)
    else:
        gpu_util = args.gpu_mem_util

    llm_kwargs = dict(
        model=args.model,
        dtype="bfloat16",
        seed=args.seed,
        gpu_memory_utilization=gpu_util,
        enable_sleep_mode=use_sleep_offload,
        enable_prefix_caching=use_route_capture,
        enable_return_routed_experts=use_route_capture,
    )
    if args.max_model_len > 0:
        llm_kwargs["max_model_len"] = args.max_model_len
    if is_fp8:
        llm_kwargs["quantization"] = "fp8"
    if args.mode == "bitwise_fp8":
        # Keep CUDA graphs for full FP8 decode speed while disabling Inductor norm/RoPE fusion
        # so vLLM uses the exact same vllm_c RMSNorm/RoPE kernels as BitwiseQwen3MoE (KL = 0.0).
        llm_kwargs["compilation_config"] = {"mode": 0, "cudagraph_mode": "FULL_DECODE_ONLY"}
    llm = LLM(**llm_kwargs)
    if args.mode in ("bitwise", "bitwise_fp8"):
        from vllm.model_executor.determinism.batch_invariant import init_batch_invariance

        init_batch_invariance()

    eval_before = None
    eval_rows: list[dict[str, str]] = []
    if args.eval_samples > 0:
        eval_rows = load_math_dataset(None, args.seed, split="test", limit=args.eval_samples)
        eval_before = evaluate_heldout(llm, eval_rows, max_tokens=args.max_tokens, seed=args.seed)
        print(
            f"[eval before] mode={args.mode} acc={eval_before['accuracy']:.4f} "
            f"({eval_before['correct']}/{eval_before['num_samples']}) "
            f"boxed={eval_before['boxed_frac']:.3f} sec={eval_before['eval_sec']:.1f}s",
            flush=True,
        )

    if use_zero_copy:
        holder: dict = {}

        def _build_zero_copy(vllm_model):
            holder["trainer"] = BitwiseQwen3MoEForCausalLM.from_vllm_model(
                vllm_model,
                lora_rank=args.lora_rank,
                lora_alpha=float(args.lora_alpha),
                router_lora_rank=args.router_lora_rank,
                expert_lora_rank=args.expert_lora_rank,
                gpu_base_fp8_experts=args.gpu_base_fp8_experts,
            )

        llm.apply_model(_build_zero_copy)
        trainer = holder["trainer"]
        print("[memory] zero-copy shared GPU weights active (0 HF reload, 0 CPU offload)", flush=True)
    else:
        if use_sleep_offload:
            llm.sleep(level=1)
            torch.cuda.empty_cache()

        hf_model = AutoModelForCausalLM.from_pretrained(
            args.model,
            dtype=torch.bfloat16,
            device_map="cuda",
        )
        trainer = BitwiseQwen3MoEForCausalLM(
            hf_model,
            lora_rank=args.lora_rank,
            lora_alpha=float(args.lora_alpha),
            router_lora_rank=args.router_lora_rank,
            expert_lora_rank=args.expert_lora_rank,
        )
        del hf_model
        gc.collect()
        torch.cuda.empty_cache()
        if use_coresident_fp8:
            print(
                f"[memory] co-resident FP8 vLLM (util={gpu_util:.2f}) + BF16 trainer in HBM (0 CPU offload)",
                flush=True,
            )

    trainer.gradient_checkpointing_enable()
    optimizer = torch.optim.AdamW(
        [p for p in trainer.parameters() if p.requires_grad],
        lr=args.lr,
        weight_decay=0.01,
    )

    slug = args.model.rstrip("/").split("/")[-1].lower()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    log_path = args.out_dir / f"grpo_moe_{slug}_{args.mode}_s{args.seed}.jsonl"
    summary_path = args.out_dir / f"grpo_moe_{slug}_{args.mode}_s{args.seed}_summary.json"
    if log_path.exists():
        log_path.unlink()

    step_records: list[dict] = []
    run_t0 = time.perf_counter()
    num_layers = len(trainer.layers)
    vllm_asleep = use_sleep_offload
    trainer_on_gpu = True
    data_cursor = 0
    gpu_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu"
    _, device_total_gib = _sample_device_used_gib()

    for step in range(1, args.steps + 1):
        step_t0 = time.perf_counter()
        torch.cuda.reset_peak_memory_stats()

        if use_sleep_offload:
            if trainer_on_gpu:
                _offload_trainer(trainer, optimizer)
                trainer_on_gpu = False
            if vllm_asleep:
                llm.wake_up()
                vllm_asleep = False

        def _generate_prompt_groups(num_prompts: int, sample_seed: int):
            nonlocal data_cursor
            batch = [data[(data_cursor + i) % len(data)] for i in range(num_prompts)]
            data_cursor = (data_cursor + num_prompts) % len(data)
            prompts = [b["prompt"] for b in batch]
            golds = [b["answer"] for b in batch]
            sampling = SamplingParams(
                n=args.group_size,
                temperature=args.temperature,
                max_tokens=args.max_tokens,
                seed=sample_seed,
                logprobs=1,
            )
            t_gen0 = time.perf_counter()
            outputs = checked_generate(llm, prompts, sampling)
            gen_sec = time.perf_counter() - t_gen0

            groups = []
            gen_tokens = 0
            for out, gold in zip(outputs, golds, strict=True):
                prompt_ids = list(out.prompt_token_ids)
                g_trajs = []
                g_rewards = []
                g_boxed = 0
                for seq in out.outputs:
                    gen_ids = list(seq.token_ids)
                    gen_tokens += len(gen_ids)
                    if extract_boxed(seq.text) is not None:
                        g_boxed += 1
                    g_rewards.append(math_reward(seq.text, gold, format_bonus=args.format_bonus))
                    roll_lps = (
                        [seq.logprobs[i][tid].logprob for i, tid in enumerate(gen_ids)] if gen_ids else []
                    )
                    re_arr = seq.routed_experts
                    g_trajs.append(
                        {
                            "prompt_ids": prompt_ids,
                            "gen_ids": gen_ids,
                            "roll_lps": roll_lps,
                            "routed_experts": re_arr.copy() if re_arr is not None else None,
                        }
                    )
                groups.append((g_trajs, g_rewards, g_boxed))
            return groups, gen_sec, gen_tokens

        rollout_sec = 0.0
        total_gen_tokens = 0
        dapo_groups_generated = 0
        dapo_groups_active = 0
        dapo_resample_rounds = 0
        target_active = max(args.prompts_per_step, 1)

        if args.dapo_dynamic_sampling:
            if args.dapo_oversample_prompts > 0:
                init_prompts = max(target_active, args.dapo_oversample_prompts)
            else:
                init_prompts = max(target_active, int(round(target_active * max(args.dapo_oversample_factor, 1.0))))
            active_groups: list[tuple[list[dict], list[float], int]] = []
            last_groups: list[tuple[list[dict], list[float], int]] = []
            max_rounds = max(args.dapo_max_resample_rounds, 0)
            for r_idx in range(max_rounds + 1):
                if r_idx == 0:
                    n_req = init_prompts
                else:
                    dapo_resample_rounds += 1
                    missing = target_active - len(active_groups)
                    n_req = min(init_prompts, max(missing, int(round(missing * max(args.dapo_oversample_factor, 1.0)))))
                groups, g_sec, g_toks = _generate_prompt_groups(n_req, args.seed + step * 100 + r_idx)
                rollout_sec += g_sec
                total_gen_tokens += g_toks
                dapo_groups_generated += len(groups)
                last_groups = groups
                flat_r = [r for _, g_rew, _ in groups for r in g_rew]
                act_idx, _ = filter_active_prompt_groups(flat_r, group_size=args.group_size)
                dapo_groups_active += len(act_idx)
                for idx in act_idx:
                    active_groups.append(groups[idx])
                if len(active_groups) >= target_active:
                    break
            kept_groups = active_groups[:target_active] if active_groups else last_groups[:target_active]
        else:
            groups, g_sec, g_toks = _generate_prompt_groups(args.prompts_per_step, args.seed + step)
            rollout_sec = g_sec
            total_gen_tokens = g_toks
            dapo_groups_generated = len(groups)
            flat_r = [r for _, g_rew, _ in groups for r in g_rew]
            act_idx, _ = filter_active_prompt_groups(flat_r, group_size=args.group_size)
            dapo_groups_active = len(act_idx)
            kept_groups = groups
        peak_device_used_gib = _sample_device_used_gib()[0]

        trajectories = []
        rewards: list[float] = []
        boxed_count = 0
        for g_trajs, g_rew, g_boxed in kept_groups:
            trajectories.extend(g_trajs)
            rewards.extend(g_rew)
            boxed_count += g_boxed
        dapo_groups_kept = len(kept_groups)
        dapo_zero_var_frac = 1.0 - (dapo_groups_active / max(dapo_groups_generated, 1))

        advantages = compute_group_advantages(
            rewards,
            group_size=args.group_size,
            normalize_std=(args.loss_type == "grpo"),
        )

        if use_sleep_offload:
            llm.sleep(level=1)
            vllm_asleep = True
            torch.cuda.empty_cache()
            _reload_trainer(trainer, optimizer)
            trainer_on_gpu = True

        train_t0 = time.perf_counter()
        trainer.train()

        all_roll_lps: list[float] = []
        all_train_lps: list[float] = []
        flip_any: list[float] = []
        flip_mean: list[float] = []
        loss_accum = 0.0
        clip_frac_accum = 0.0
        mean_ratio_accum = 0.0
        abs_log_ratio_accum = 0.0
        max_ratio = 0.0
        n_active = 0
        use_gspo = (args.mode == "fp8_gspo") or (args.loss_type == "gspo")

        def _process_packed_group(items: list[tuple[dict, float]], requires_grad: bool, log_metrics: bool) -> None:
            nonlocal loss_accum, clip_frac_accum, mean_ratio_accum, abs_log_ratio_accum, max_ratio, n_active
            if not items:
                return
            seq_tensors = [
                torch.tensor(t["prompt_ids"] + t["gen_ids"][:-1], dtype=torch.long, device="cuda")
                for t, _ in items
            ]
            forced_cat = None
            if use_rr:
                f_list = []
                all_ok = True
                for (t, _), st in zip(items, seq_tensors):
                    ft = _as_routing_tensor(t["routed_experts"], int(st.shape[0]), st.device)
                    if ft is None or ft.shape[0] != int(st.shape[0]):
                        all_ok = False
                        break
                    f_list.append(ft)
                if all_ok and f_list:
                    forced_cat = torch.cat(f_list, dim=0)

            with torch.set_grad_enabled(requires_grad):
                use_chunked_head = args.lm_head_chunk_size > 0
                packed_out = trainer.forward_packed(
                    seq_tensors,
                    forced_routed_experts=forced_cat,
                    capture_routing=log_metrics,
                    return_hidden_states=use_chunked_head,
                )
                tr_routing = trainer.collect_captured_routing() if log_metrics else []

                if use_chunked_head:
                    gen_h_list = []
                    gen_t_list = []
                    gen_lens = []
                    offset = 0
                    for (traj, _), st in zip(items, seq_tensors):
                        sl = int(st.shape[0])
                        start = len(traj["prompt_ids"]) - 1
                        end = start + len(traj["gen_ids"])
                        gen_h_list.append(packed_out[offset + start : offset + end])
                        gen_t_list.append(torch.tensor(traj["gen_ids"], dtype=torch.long, device="cuda"))
                        gen_lens.append(len(traj["gen_ids"]))
                        offset += sl
                    cat_lps = chunked_lm_head_logprobs(
                        torch.cat(gen_h_list, dim=0),
                        trainer.lm_head_weight,
                        torch.cat(gen_t_list, dim=0),
                        chunk_size=args.lm_head_chunk_size,
                    )
                    per_seq_lps = list(torch.split(cat_lps, gen_lens, dim=0))
                else:
                    per_seq_lps = []
                    offset = 0
                    for (traj, _), st in zip(items, seq_tensors):
                        sl = int(st.shape[0])
                        seq_logits = packed_out[offset : offset + sl]
                        start = len(traj["prompt_ids"]) - 1
                        end = start + len(traj["gen_ids"])
                        log_probs = F.log_softmax(seq_logits[start:end].float(), dim=-1)
                        target = torch.tensor(traj["gen_ids"], dtype=torch.long, device="cuda")
                        per_seq_lps.append(log_probs.gather(-1, target.unsqueeze(-1)).squeeze(-1))
                        offset += sl

                total_loss = None
                offset = 0
                for (traj, adv), st, train_lps in zip(items, seq_tensors, per_seq_lps):
                    sl = int(st.shape[0])
                    prompt_ids = traj["prompt_ids"]

                    if log_metrics:
                        all_roll_lps.extend(traj["roll_lps"])
                        all_train_lps.extend(train_lps.detach().cpu().tolist())

                        re_arr = traj["routed_experts"]
                        if re_arr is not None and getattr(re_arr, "ndim", 0) == 3 and tr_routing:
                            n_lay = min(int(re_arr.shape[1]), len(tr_routing))
                            gen_r, gen_t = [], []
                            t_common = min(int(re_arr.shape[0]), sl)
                            if t_common > len(prompt_ids):
                                for lidx in range(n_lay):
                                    gen_r.extend(re_arr[len(prompt_ids) : t_common, lidx, :].tolist())
                                    gen_t.extend(tr_routing[lidx][offset + len(prompt_ids) : offset + t_common])
                            if gen_r:
                                fstats = compute_expert_flip_rate(gen_r, gen_t)
                                flip_any.append(fstats.any_flip_frac)
                                flip_mean.append(fstats.mean_experts_flipped)

                    if requires_grad:
                        roll_t = torch.tensor(traj["roll_lps"], dtype=torch.float32, device="cuda")
                        adv_t = torch.full_like(train_lps, float(adv))
                        mask_t = torch.ones_like(train_lps)
                        if use_gspo:
                            loss, m = gspo_loss_torch(
                                train_lps,
                                roll_t,
                                adv_t,
                                mask_t,
                                clip_eps=args.gspo_clip_eps,
                            )
                        elif args.loss_type == "ppo":
                            loss, m = ppo_loss_torch(
                                train_lps,
                                roll_t,
                                adv_t,
                                mask_t,
                                clip_eps=args.gspo_clip_eps,
                            )
                        else:
                            loss, m = grpo_tis_loss_torch(
                                train_lps,
                                roll_t,
                                adv_t,
                                mask_t,
                                tis_clip=tis_clip,
                                length_norm=(float(args.max_tokens) if args.loss_type == "dr_grpo" else None),
                            )
                        scaled = loss / max(len(trajectories), 1)
                        total_loss = scaled if total_loss is None else (total_loss + scaled)
                        loss_accum += m["pg_loss"]
                        clip_frac_accum += m["tis_clip_frac"]
                        mean_ratio_accum += m["mean_is_ratio"]
                        abs_log_ratio_accum += m.get("mean_abs_log_ratio", 0.0)
                        max_ratio = max(max_ratio, m["max_is_ratio"])
                        n_active += 1
                    offset += sl

                if requires_grad and total_loss is not None:
                    total_loss.backward()

        def _chunk_by_tokens(items: list[tuple[dict, float]], max_toks: int = 8192) -> list[list[tuple[dict, float]]]:
            chunks: list[list[tuple[dict, float]]] = []
            cur: list[tuple[dict, float]] = []
            cur_toks = 0
            for item in items:
                sl = len(item[0]["prompt_ids"]) + len(item[0]["gen_ids"])
                if cur and cur_toks + sl > max_toks:
                    chunks.append(cur)
                    cur = []
                    cur_toks = 0
                cur.append(item)
                cur_toks += sl
            if cur:
                chunks.append(cur)
            return chunks

        non_empty = [(t, a) for t, a in zip(trajectories, advantages) if t["gen_ids"]]
        active_items = [(t, a) for t, a in non_empty if a != 0.0]
        inactive_items = [(t, a) for t, a in non_empty if a == 0.0]

        ppo_epochs_run = 0
        ppo_stop_reason: str | None = None
        epoch_clip_fracs: list[float] = []
        epoch_abs_log_ratios: list[float] = []
        weights_dirty: bool = False
        for ppo_ep in range(max(args.ppo_epochs, 1)):
            optimizer.zero_grad(set_to_none=True)
            log_m = (ppo_ep == 0)
            ep_active_before = n_active
            ep_clip_before = clip_frac_accum
            ep_abs_log_before = abs_log_ratio_accum
            if args.pack_batch:
                for chunk in _chunk_by_tokens(active_items, max_toks=args.pack_max_tokens):
                    _process_packed_group(chunk, requires_grad=True, log_metrics=log_m)
                if log_m:
                    for chunk in _chunk_by_tokens(inactive_items, max_toks=args.pack_max_tokens):
                        _process_packed_group(chunk, requires_grad=False, log_metrics=True)
            else:
                for traj, adv in non_empty:
                    if adv == 0.0 and not log_m:
                        continue
                    _process_packed_group([(traj, adv)], requires_grad=(adv != 0.0), log_metrics=log_m)
            peak_device_used_gib = max(peak_device_used_gib, _sample_device_used_gib()[0])

            ep_count = n_active - ep_active_before
            if ep_count > 0:
                ep_clip = (clip_frac_accum - ep_clip_before) / ep_count
                ep_abs_log = (abs_log_ratio_accum - ep_abs_log_before) / ep_count
                epoch_clip_fracs.append(ep_clip)
                epoch_abs_log_ratios.append(ep_abs_log)

                # Reject an over-threshold update before applying it; epoch 0 always steps.
                if args.adaptive_ppo_epochs and ppo_ep > 0:
                    stop_now, reason = should_stop_ppo_epochs(
                        ep_clip,
                        ep_abs_log,
                        max_clip_frac=args.max_clip_frac,
                        target_kl=args.target_kl,
                    )
                    if stop_now:
                        ppo_stop_reason = reason
                        optimizer.zero_grad(set_to_none=True)
                        break

                torch.nn.utils.clip_grad_norm_(
                    [p for p in trainer.parameters() if p.requires_grad],
                    max_norm=1.0,
                )
                optimizer.step()
                weights_dirty = True
                ppo_epochs_run += 1

                # bitwise_fp8 reads vLLM's FP8 weights directly in forward, so sync between mini-epochs.
                if args.mode == "bitwise_fp8" and (ppo_ep + 1) < args.ppo_epochs:
                    mid_weights = [
                        (name, tensor.detach().contiguous().clone())
                        for name, tensor in trainer.iter_vllm_merged_weights()
                    ]
                    sync_lora_to_vllm(llm, mid_weights, is_fp8=True, trainer=trainer)
                    weights_dirty = False
                    del mid_weights
            else:
                break
        optimizer.zero_grad(set_to_none=True)
        train_sec = time.perf_counter() - train_t0

        weights = [
            (name, tensor.detach().contiguous().clone())
            for name, tensor in trainer.iter_vllm_merged_weights()
        ] if weights_dirty else []
        if use_sleep_offload:
            _offload_trainer(trainer, optimizer)
            trainer_on_gpu = False
            llm.wake_up()
            vllm_asleep = False
        sync_skipped: bool = not weights_dirty
        sync_sec = 0.0 if sync_skipped else sync_lora_to_vllm(llm, weights, is_fp8=is_fp8, trainer=trainer)
        peak_device_used_gib = max(peak_device_used_gib, _sample_device_used_gib()[0])
        del weights

        if all_roll_lps:
            mismatch = compute_logprob_mismatch(all_roll_lps, all_train_lps)
            kl_k3 = mismatch.kl_k3
            max_abs_diff = mismatch.max_abs_diff
            bitwise_exact_frac = mismatch.bitwise_exact_frac
        else:
            kl_k3 = 0.0
            max_abs_diff = 0.0
            bitwise_exact_frac = 1.0
        peak_hbm_gb = torch.cuda.max_memory_allocated() / 1e9
        peak_alloc_gib = torch.cuda.max_memory_allocated() / 1024**3
        peak_reserved_gib = torch.cuda.max_memory_reserved() / 1024**3
        step_flip_rate = (sum(flip_any) / len(flip_any)) if flip_any else None
        accepted_gen_tokens = sum(len(t["gen_ids"]) for t in trajectories)
        step_sec = time.perf_counter() - step_t0
        rec = {
            "step": step,
            "mean_reward": sum(rewards) / max(len(rewards), 1),
            "boxed_frac": boxed_count / max(len(rewards), 1),
            "rollout_sec": rollout_sec,
            "rollout_tok_per_sec": total_gen_tokens / max(rollout_sec, 1e-6),
            "train_sec": train_sec,
            "sync_sec": sync_sec,
            "sync_skipped": sync_skipped,
            "step_sec": step_sec,
            "accepted_gen_tokens": accepted_gen_tokens,
            "accepted_train_tok_per_sec": accepted_gen_tokens / max(step_sec, 1e-6),
            "peak_hbm_gb": peak_hbm_gb,
            "peak_alloc_gib": peak_alloc_gib,
            "peak_reserved_gib": peak_reserved_gib,
            "peak_device_used_gib": peak_device_used_gib,
            "device_total_gib": device_total_gib,
            "gpu_name": gpu_name,
            "dapo_groups_generated": dapo_groups_generated,
            "dapo_groups_active": dapo_groups_active,
            "dapo_groups_kept": dapo_groups_kept,
            "dapo_zero_var_frac": dapo_zero_var_frac,
            "dapo_resample_rounds": dapo_resample_rounds,
            "dapo_underfilled": dapo_groups_kept < target_active,
            "kl_k3": kl_k3,
            "max_abs_diff": max_abs_diff,
            "bitwise_exact_frac": bitwise_exact_frac,
            "expert_flip_rate": {
                "any_flip_frac": step_flip_rate,
                "mean_experts_flipped": (sum(flip_mean) / len(flip_mean)) if flip_mean else None,
                "num_layers": num_layers,
            },
            "tis_clip_frac": clip_frac_accum / max(n_active, 1),
            "mean_is_ratio": mean_ratio_accum / max(n_active, 1),
            "max_is_ratio": max_ratio,
            "pg_loss": loss_accum / max(n_active, 1),
            "ppo_epochs_run": ppo_epochs_run,
            "ppo_stop_reason": ppo_stop_reason,
            "epoch_clip_fracs": epoch_clip_fracs,
            "epoch_abs_log_ratios": epoch_abs_log_ratios,
        }
        step_records.append(rec)
        with log_path.open("a") as f:
            f.write(json.dumps(rec) + "\n")
        print(
            f"[step {step}/{args.steps}] mode={args.mode} rew={rec['mean_reward']:.3f} "
            f"boxed={rec['boxed_frac']:.3f} tok/s={rec['rollout_tok_per_sec']:.1f} "
            f"kl_k3={kl_k3:.2e} ep={ppo_epochs_run}/{args.ppo_epochs}({ppo_stop_reason or 'full'}) "
            f"act={dapo_groups_active}/{dapo_groups_generated} "
            f"flip={'n/a' if step_flip_rate is None else f'{step_flip_rate:.4f}'} "
            f"hbm={peak_hbm_gb:.1f}GB alloc={peak_alloc_gib:.1f}GiB dev={peak_device_used_gib:.1f}GiB "
            f"sync={sync_sec:.2f}s",
            flush=True,
        )

    eval_after = None
    if eval_rows:
        eval_after = evaluate_heldout(llm, eval_rows, max_tokens=args.max_tokens, seed=args.seed)
        print(
            f"[eval after] mode={args.mode} acc={eval_after['accuracy']:.4f} "
            f"({eval_after['correct']}/{eval_after['num_samples']}) "
            f"boxed={eval_after['boxed_frac']:.3f} sec={eval_after['eval_sec']:.1f}s",
            flush=True,
        )

    summary = {
        "model": args.model,
        "mode": args.mode,
        "env": applied_env,
        "tis_clip": tis_clip,
        "loss_type": args.loss_type,
        "max_tokens": args.max_tokens,
        "steps": args.steps,
        "prompts_per_step": args.prompts_per_step,
        "group_size": args.group_size,
        "lm_head_chunk_size": args.lm_head_chunk_size,
        "dapo_dynamic_sampling": args.dapo_dynamic_sampling,
        "dapo_oversample_factor": args.dapo_oversample_factor,
        "adaptive_ppo_epochs": args.adaptive_ppo_epochs,
        "max_clip_frac": args.max_clip_frac,
        "target_kl": args.target_kl,
        "lora_rank": args.lora_rank,
        "router_lora_rank": args.router_lora_rank,
        "expert_lora_rank": args.expert_lora_rank,
        "total_sec": time.perf_counter() - run_t0,
        "mean_rollout_tok_per_sec": (
            sum(r["rollout_tok_per_sec"] for r in step_records) / max(len(step_records), 1)
        ),
        "mean_accepted_train_tok_per_sec": (
            sum(r["accepted_train_tok_per_sec"] for r in step_records) / max(len(step_records), 1)
        ),
        "dapo_underfilled_frac": (
            sum(r["dapo_underfilled"] for r in step_records) / max(len(step_records), 1)
        ),
        "max_peak_hbm_gb": max((r["peak_hbm_gb"] for r in step_records), default=0.0),
        "gpu_name": gpu_name,
        "device_total_gib": device_total_gib,
        "max_peak_alloc_gib": max((r["peak_alloc_gib"] for r in step_records), default=0.0),
        "max_peak_reserved_gib": max((r["peak_reserved_gib"] for r in step_records), default=0.0),
        "max_peak_device_used_gib": max((r["peak_device_used_gib"] for r in step_records), default=0.0),
        "mean_dapo_zero_var_frac": (
            sum(r["dapo_zero_var_frac"] for r in step_records) / max(len(step_records), 1)
        ),
        "mean_ppo_epochs_run": (
            sum(r["ppo_epochs_run"] for r in step_records) / max(len(step_records), 1)
        ),
        "early_stop_frac": (
            sum(1 for r in step_records if r["ppo_stop_reason"] is not None) / max(len(step_records), 1)
        ),
        "mean_kl_k3": sum(r["kl_k3"] for r in step_records) / max(len(step_records), 1),
        "max_abs_diff": max((r["max_abs_diff"] for r in step_records), default=0.0),
        "mean_sync_sec": sum(r["sync_sec"] for r in step_records) / max(len(step_records), 1),
        "mean_reward": sum(r["mean_reward"] for r in step_records) / max(len(step_records), 1),
        "mean_expert_flip_rate": _mean_expert_flip_rate(step_records),
        "eval_before": eval_before,
        "eval_after": eval_after,
        "steps_log": step_records,
    }
    if args.save_lora_path is not None:
        args.save_lora_path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(
            {
                "model": args.model,
                "mode": args.mode,
                "seed": args.seed,
                "steps": args.steps,
                "lora_rank": args.lora_rank,
                "lora_alpha": args.lora_alpha,
                "router_lora_rank": args.router_lora_rank,
                "expert_lora_rank": args.expert_lora_rank,
                "state_dict": {
                    k: v.detach().cpu()
                    for k, v in trainer.state_dict().items()
                    if any(
                        k.endswith(sfx)
                        for sfx in ("lora_A", "lora_B", "lora_A13", "lora_B13", "lora_A2", "lora_B2")
                    )
                },
            },
            args.save_lora_path,
        )
    summary_path.write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps({k: v for k, v in summary.items() if k != "steps_log"}, indent=2))


if __name__ == "__main__":
    main()
