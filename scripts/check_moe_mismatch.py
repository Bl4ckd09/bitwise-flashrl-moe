#!/usr/bin/env python3
"""Phase-1 H200 MoE audit: logprob mismatch, batch invariance, and top-k expert routing flips.

Measures on Qwen/Qwen3-30B-A3B (48 layers, 128 experts, top-8):
  1. Rollout throughput (8 prompts x 256 tokens) across baseline, bitwise, flashrl_fp8, bitwise_fp8.
  2. vLLM BS=1 vs BS=8 batch invariance at temperature=0.0.
  3. Train-inference logprob mismatch (vLLM rollout vs stock HF Qwen3MoeForCausalLM BF16).
  4. Top-8 expert routing flip rate across all 48 layers (overall + depth quartiles).
"""

from __future__ import annotations

import argparse
import gc
import json
import os
from pathlib import Path
import time

from bitwise_flashrl_moe.metrics import (
    compute_expert_flip_rate,
    compute_logprob_mismatch,
)


def configure_env(mode: str) -> dict[str, str]:
    applied: dict[str, str] = {
        "VLLM_ENABLE_V1_MULTIPROCESSING": "0",
    }
    if mode in ("bitwise", "bitwise_fp8"):
        applied["VLLM_BATCH_INVARIANT"] = "1"
    for k, v in applied.items():
        os.environ[k] = v
    return applied


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", default="Qwen/Qwen3-30B-A3B")
    p.add_argument(
        "--mode",
        choices=("baseline", "bitwise", "flashrl_fp8", "bitwise_fp8"),
        default="baseline",
    )
    p.add_argument("--prompts", type=Path, default=Path("prompts_math.json"))
    p.add_argument("--max-tokens", type=int, default=256)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--gpu-mem-util", type=float, default=0.75)
    p.add_argument("--out", type=Path, default=None)
    return p.parse_args()


def main() -> None:
    args = parse_args()
    applied_env = configure_env(args.mode)

    import torch
    import torch.nn.functional as F
    from transformers import AutoModelForCausalLM
    from vllm import LLM, SamplingParams

    items = json.loads(args.prompts.read_text())
    prompts = [x["prompt"] for x in items]
    t0 = time.perf_counter()

    llm_kwargs = dict(
        model=args.model,
        dtype="bfloat16",
        seed=args.seed,
        gpu_memory_utilization=args.gpu_mem_util,
        enable_return_routed_experts=True,
    )
    if args.mode in ("flashrl_fp8", "bitwise_fp8"):
        llm_kwargs["quantization"] = "fp8"
    llm = LLM(**llm_kwargs)

    sampling = SamplingParams(
        temperature=0.0,
        max_tokens=args.max_tokens,
        seed=args.seed,
        logprobs=1,
    )

    # 1. Batch-8 rollout
    gen_t0 = time.perf_counter()
    outputs = llm.generate(prompts, sampling)
    gen_elapsed = time.perf_counter() - gen_t0

    # 2. BS=1 vs BS=8 batch invariance check on prompt[0]
    single_out = llm.generate([prompts[0]], sampling)[0].outputs[0]
    batch_out = outputs[0].outputs[0]
    n_common = min(len(single_out.token_ids), len(batch_out.token_ids))
    lp_bs1 = [single_out.logprobs[i][single_out.token_ids[i]].logprob for i in range(n_common)]
    lp_bs8 = [batch_out.logprobs[i][batch_out.token_ids[i]].logprob for i in range(n_common)]
    batch_inv_stats = {
        "tokens_match_exact": list(single_out.token_ids) == list(batch_out.token_ids),
        **compute_logprob_mismatch(lp_bs1, lp_bs8).to_dict(),
    }

    rollout_records = []
    total_gen_tokens = 0
    for out in outputs:
        seq = out.outputs[0]
        g_ids = list(seq.token_ids)
        total_gen_tokens += len(g_ids)
        roll_lps = [seq.logprobs[i][tid].logprob for i, tid in enumerate(g_ids)]
        re_arr = seq.routed_experts
        rollout_records.append(
            {
                "prompt_ids": list(out.prompt_token_ids),
                "gen_ids": g_ids,
                "roll_lps": roll_lps,
                "routed_experts": re_arr.copy() if re_arr is not None else None,
            }
        )
    re0 = rollout_records[0]["routed_experts"]
    print(f"[routed-experts] vllm shape={None if re0 is None else re0.shape} dtype={None if re0 is None else re0.dtype}")

    # Free vLLM before loading 61 GB BF16 HF model on the same 141 GB H200
    del llm
    gc.collect()
    torch.cuda.empty_cache()

    # 4. Score exact generated tokens + capture HF router top-8 IDs on Qwen3MoeForCausalLM BF16
    hf_model = AutoModelForCausalLM.from_pretrained(
        args.model,
        dtype=torch.bfloat16,
        device_map="cuda",
    )
    hf_model.eval()
    num_layers = len(hf_model.model.layers)
    top_k = int(getattr(hf_model.config, "num_experts_per_tok", 8))

    # Per-layer storage for current forward pass
    cur_hf_topk: dict[int, list[list[int]]] = {}
    hf_handles = []
    for idx, layer in enumerate(hf_model.model.layers):
        mlp = getattr(layer, "mlp", None)
        gate = getattr(mlp, "gate", None) if mlp is not None else None
        if gate is None:
            continue

        def _make_hf_hook(layer_idx: int):
            def _hook(_mod, _inp, out):
                if isinstance(out, tuple) and len(out) >= 3 and isinstance(out[2], torch.Tensor):
                    sel = out[2].reshape(-1, out[2].shape[-1])
                    cur_hf_topk[layer_idx] = sel.detach().cpu().tolist()
                    return
                logits = out[0] if isinstance(out, tuple) else out
                logits2d = logits.reshape(-1, logits.shape[-1])
                topk_idx = torch.topk(logits2d.detach().float(), k=top_k, dim=-1).indices
                cur_hf_topk[layer_idx] = topk_idx.cpu().tolist()
            return _hook

        hf_handles.append(gate.register_forward_hook(_make_hf_hook(idx)))

    all_roll_lps: list[float] = []
    all_train_lps: list[float] = []
    # Accumulate (vllm_topk, hf_topk) per layer across all 8 prompts (gen tokens only + all tokens)
    vllm_by_layer: dict[int, list[list[int]]] = {i: [] for i in range(num_layers)}
    hf_by_layer: dict[int, list[list[int]]] = {i: [] for i in range(num_layers)}
    vllm_gen_by_layer: dict[int, list[list[int]]] = {i: [] for i in range(num_layers)}
    hf_gen_by_layer: dict[int, list[list[int]]] = {i: [] for i in range(num_layers)}

    with torch.no_grad():
        for rec in rollout_records:
            p_ids, g_ids = rec["prompt_ids"], rec["gen_ids"]
            cur_hf_topk.clear()
            full_ids = torch.tensor([p_ids + g_ids], dtype=torch.long, device="cuda")
            logits = hf_model(full_ids).logits[0]
            start = len(p_ids) - 1
            end = start + len(g_ids)
            log_probs = F.log_softmax(logits[start:end].float(), dim=-1)
            target = torch.tensor(g_ids, dtype=torch.long, device="cuda")
            train_lps = log_probs.gather(-1, target.unsqueeze(-1)).squeeze(-1).cpu().tolist()
            all_roll_lps.extend(rec["roll_lps"])
            all_train_lps.extend(train_lps)

            re_arr = rec["routed_experts"]
            if re_arr is not None and re_arr.ndim == 3 and cur_hf_topk:
                # vLLM routed_experts shape is (num_tokens, num_layers, top_k)
                if re_arr.shape[1] == num_layers:
                    seq_t = re_arr.shape[0]
                    for lidx in range(num_layers):
                        if lidx not in cur_hf_topk:
                            continue
                        hf_seq = cur_hf_topk[lidx]
                        t_common = min(seq_t, len(hf_seq))
                        v_list = re_arr[:t_common, lidx, :].tolist()
                        h_list = hf_seq[:t_common]
                        vllm_by_layer[lidx].extend(v_list)
                        hf_by_layer[lidx].extend(h_list)
                        if t_common > len(p_ids):
                            vllm_gen_by_layer[lidx].extend(v_list[len(p_ids) :])
                            hf_gen_by_layer[lidx].extend(h_list[len(p_ids) :])

    for h in hf_handles:
        h.remove()

    mismatch = compute_logprob_mismatch(all_roll_lps, all_train_lps)

    # Compute overall, gen-only, and depth-quartile expert routing flip rates
    common_layers = [lidx for lidx in range(num_layers) if vllm_by_layer[lidx] and hf_by_layer[lidx]]
    expert_flip_report = None
    if common_layers:
        all_r_slots, all_t_slots = [], []
        gen_r_slots, gen_t_slots = [], []
        by_quartile: dict[str, dict] = {}
        q_size = max(len(common_layers) // 4, 1)
        for q_idx in range(4):
            q_layers = common_layers[q_idx * q_size : (q_idx + 1) * q_size if q_idx < 3 else len(common_layers)]
            if not q_layers:
                continue
            qr, qt = [], []
            for lidx in q_layers:
                qr.extend(vllm_gen_by_layer[lidx] or vllm_by_layer[lidx])
                qt.extend(hf_gen_by_layer[lidx] or hf_by_layer[lidx])
                all_r_slots.extend(vllm_by_layer[lidx])
                all_t_slots.extend(hf_by_layer[lidx])
                gen_r_slots.extend(vllm_gen_by_layer[lidx])
                gen_t_slots.extend(hf_gen_by_layer[lidx])
            by_quartile[f"layers_{q_layers[0]}_{q_layers[-1]}"] = compute_expert_flip_rate(qr, qt).to_dict()

        expert_flip_report = {
            "num_layers_captured": len(common_layers),
            "overall_all_tokens": compute_expert_flip_rate(all_r_slots, all_t_slots).to_dict(),
            "overall_gen_tokens": compute_expert_flip_rate(gen_r_slots, gen_t_slots).to_dict() if gen_r_slots else None,
            "by_depth_gen_tokens": by_quartile,
        }

    report = {
        "model": args.model,
        "mode": args.mode,
        "env": applied_env,
        "num_prompts": len(prompts),
        "total_gen_tokens": total_gen_tokens,
        "rollout_tok_per_sec": total_gen_tokens / max(gen_elapsed, 1e-6),
        "elapsed_sec": time.perf_counter() - t0,
        "train_inference_mismatch": mismatch.to_dict(),
        "vllm_batch_invariance": batch_inv_stats,
        "expert_flip_stats": expert_flip_report,
    }

    slug = args.model.rstrip("/").split("/")[-1].lower()
    out_path = args.out or Path("results") / f"moe_audit_{slug}_{args.mode}.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
