#!/usr/bin/env python3
"""Phase-2 H200 verification: BitwiseQwen3MoEForCausalLM vs vLLM (VLLM_BATCH_INVARIANT=1).

Verifies on Qwen/Qwen3-30B-A3B (48 layers, 128 experts, top-8):
  1. Top-8 expert routing flip rate across all 48 layers (target: 0.0%).
  2. Train-inference logprob mismatch across all 2,048 generated tokens (target: KL = 0.0, max|Δlogp| = 0.0).
  3. Differentiable backward pass through attention LoRA (q/k/v/o) + router LoRA (gate).
"""

from __future__ import annotations

import argparse
import gc
import json
import os
from pathlib import Path
import time

from bitwise_flashrl_moe.metrics import compute_expert_flip_rate, compute_logprob_mismatch


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", default="Qwen/Qwen3-30B-A3B")
    p.add_argument("--prompts", type=Path, default=Path("prompts_math.json"))
    p.add_argument("--max-tokens", type=int, default=256)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--lora-rank", type=int, default=32)
    p.add_argument("--router-lora-rank", type=int, default=8)
    p.add_argument("--out", type=Path, default=None)
    return p.parse_args()


def main() -> None:
    args = parse_args()
    os.environ["VLLM_ENABLE_V1_MULTIPROCESSING"] = "0"
    os.environ["VLLM_BATCH_INVARIANT"] = "1"

    import torch
    import torch.nn.functional as F
    from transformers import AutoModelForCausalLM
    from vllm import LLM, SamplingParams
    from vllm.model_executor.determinism.batch_invariant import init_batch_invariance

    from bitwise_flashrl_moe.bitwise_qwen3_moe import BitwiseQwen3MoEForCausalLM

    items = json.loads(args.prompts.read_text())
    prompts = [x["prompt"] for x in items]
    t0 = time.perf_counter()

    # 1. Generate batch-8 rollouts with vLLM (VLLM_BATCH_INVARIANT=1) + native routed_experts
    llm = LLM(
        model=args.model,
        dtype="bfloat16",
        seed=args.seed,
        gpu_memory_utilization=0.75,
        enable_return_routed_experts=True,
    )
    sampling = SamplingParams(temperature=0.0, max_tokens=args.max_tokens, seed=args.seed, logprobs=1)
    outputs = llm.generate(prompts, sampling)

    rollout_records = []
    for out in outputs:
        seq = out.outputs[0]
        g_ids = list(seq.token_ids)
        roll_lps = [seq.logprobs[i][tid].logprob for i, tid in enumerate(g_ids)]
        rollout_records.append(
            {
                "prompt_ids": list(out.prompt_token_ids),
                "gen_ids": g_ids,
                "roll_lps": roll_lps,
                "routed_experts": seq.routed_experts.copy() if seq.routed_experts is not None else None,
            }
        )

    del llm
    gc.collect()
    torch.cuda.empty_cache()

    # 2. Ensure batch-invariant aten::mm overrides are active for BitwiseQwen3MoEForCausalLM
    init_batch_invariance()

    hf_model = AutoModelForCausalLM.from_pretrained(
        args.model,
        dtype=torch.bfloat16,
        device_map="cuda",
    )
    trainer = BitwiseQwen3MoEForCausalLM(
        hf_model,
        lora_rank=args.lora_rank,
        lora_alpha=float(args.lora_rank * 2),
        router_lora_rank=args.router_lora_rank,
    )
    del hf_model
    gc.collect()
    torch.cuda.empty_cache()

    trainer.eval()
    num_layers = len(trainer.layers)

    all_roll_lps: list[float] = []
    all_train_lps: list[float] = []
    vllm_gen_by_layer: dict[int, list[list[int]]] = {i: [] for i in range(num_layers)}
    train_gen_by_layer: dict[int, list[list[int]]] = {i: [] for i in range(num_layers)}
    first_div_info = None

    with torch.no_grad():
        for rec_idx, rec in enumerate(rollout_records):
            p_ids, g_ids = rec["prompt_ids"], rec["gen_ids"]
            full_ids = torch.tensor([p_ids + g_ids], dtype=torch.long, device="cuda")
            logits = trainer(full_ids, capture_routing=True)[0]
            start = len(p_ids) - 1
            end = start + len(g_ids)
            log_probs = F.log_softmax(logits[start:end].float(), dim=-1)
            target = torch.tensor(g_ids, dtype=torch.long, device="cuda")
            train_lps = log_probs.gather(-1, target.unsqueeze(-1)).squeeze(-1).cpu().tolist()
            all_roll_lps.extend(rec["roll_lps"])
            all_train_lps.extend(train_lps)

            if first_div_info is None:
                for tok_i, (rlp, tlp) in enumerate(zip(rec["roll_lps"], train_lps)):
                    if abs(rlp - tlp) > 0.0:
                        first_div_info = {
                            "prompt_idx": rec_idx,
                            "gen_pos": tok_i,
                            "seq_pos": len(p_ids) + tok_i,
                            "roll_lp": rlp,
                            "train_lp": tlp,
                            "abs_diff": abs(rlp - tlp),
                        }
                        break

            re_arr = rec["routed_experts"]
            tr_routing = trainer.collect_captured_routing()
            if re_arr is not None and re_arr.ndim == 3 and len(tr_routing) == num_layers:
                seq_t = re_arr.shape[0]
                for lidx in range(num_layers):
                    t_common = min(seq_t, len(tr_routing[lidx]))
                    if t_common > len(p_ids):
                        vllm_gen_by_layer[lidx].extend(re_arr[len(p_ids) : t_common, lidx, :].tolist())
                        train_gen_by_layer[lidx].extend(tr_routing[lidx][len(p_ids) : t_common])

    mismatch = compute_logprob_mismatch(all_roll_lps, all_train_lps)

    gen_r_slots, gen_t_slots = [], []
    by_quartile: dict[str, dict] = {}
    q_size = max(num_layers // 4, 1)
    for q_idx in range(4):
        q_layers = list(range(q_idx * q_size, (q_idx + 1) * q_size if q_idx < 3 else num_layers))
        qr, qt = [], []
        for lidx in q_layers:
            qr.extend(vllm_gen_by_layer[lidx])
            qt.extend(train_gen_by_layer[lidx])
            gen_r_slots.extend(vllm_gen_by_layer[lidx])
            gen_t_slots.extend(train_gen_by_layer[lidx])
        if qr:
            by_quartile[f"layers_{q_layers[0]}_{q_layers[-1]}"] = compute_expert_flip_rate(qr, qt).to_dict()

    # 3. Verify differentiable LoRA backward pass (attention q/k/v/o + router gate)
    trainer.train()
    trainer.gradient_checkpointing_enable()
    rec0 = rollout_records[0]
    p_ids, g_ids = rec0["prompt_ids"], rec0["gen_ids"][:64]
    full_ids = torch.tensor([p_ids + g_ids], dtype=torch.long, device="cuda")
    logits = trainer(full_ids)[0]
    start = len(p_ids) - 1
    end = start + len(g_ids)
    log_probs = F.log_softmax(logits[start:end].float(), dim=-1)
    target = torch.tensor(g_ids, dtype=torch.long, device="cuda")
    loss = -log_probs.gather(-1, target.unsqueeze(-1)).mean()
    loss.backward()

    lora_params = [p for p in trainer.parameters() if p.requires_grad]
    finite_grads = sum(1 for p in lora_params if p.grad is not None and torch.isfinite(p.grad).all())
    nonzero_grads = sum(1 for p in lora_params if p.grad is not None and p.grad.abs().sum().item() > 0)
    gate_nonzero = sum(
        1
        for l in trainer.layers
        if l.gate.lora_B is not None and l.gate.lora_B.grad is not None and l.gate.lora_B.grad.abs().sum().item() > 0
    )

    report = {
        "model": args.model,
        "elapsed_sec": time.perf_counter() - t0,
        "train_inference_mismatch": mismatch.to_dict(),
        "first_divergence": first_div_info,
        "expert_flip_stats": {
            "num_layers_captured": num_layers,
            "overall_gen_tokens": compute_expert_flip_rate(gen_r_slots, gen_t_slots).to_dict()
            if gen_r_slots
            else None,
            "by_depth_gen_tokens": by_quartile,
        },
        "backward_check": {
            "loss": float(loss.detach().cpu()),
            "total_lora_params": len(lora_params),
            "finite_grads": finite_grads,
            "nonzero_grads": nonzero_grads,
            "router_lora_B_nonzero_layers": gate_nonzero,
        },
    }

    out_path = args.out or Path("results/verify_bitwise_qwen3-30b-a3b.json")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
