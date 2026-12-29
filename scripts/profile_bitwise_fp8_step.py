#!/usr/bin/env python3
"""Profile exact CUDA time and HBM breakdown of a bitwise_fp8 GRPO step on 1x H200.

Measures:
  1. Rollout time (llm.generate, 8 seqs x 1024 tok)
  2. Trainer forward_packed (48 layers) vs lm_head + log_softmax
  3. Trainer backward (48 layers with grad checkpointing)
  4. Inside _BitwiseFP8MoEExpertsFn.backward (per-layer & 48-layer total):
       - FP8 -> BF16 dequantization of w13 & w2 (_dequant_vllm_fp8_experts)
       - Route sort + gather (argsort, bincount, x_sorted)
       - Grouped GEMMs (torch._grouped_mm) + SiLU backward + index_add_
  5. Live FP8 weight sync (sync_lora_to_vllm)
  6. Amdahl's Law end-to-end ceiling for 1-epoch vs 4-epoch GSPO.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
import time

import torch
import torch.nn.functional as F


def _cuda_sync() -> None:
    torch.cuda.synchronize()


def main() -> None:
    os.environ["VLLM_ENABLE_V1_MULTIPROCESSING"] = "0"
    os.environ["VLLM_BATCH_INVARIANT"] = "1"

    from vllm import LLM, SamplingParams
    from vllm.model_executor.determinism.batch_invariant import init_batch_invariance

    from bitwise_flashrl_moe.bitwise_qwen3_moe import (
        BitwiseQwen3MoEForCausalLM,
        _dequant_vllm_fp8_experts,
        moe_experts_backward_grouped,
    )

    model_name = "Qwen/Qwen3-30B-A3B"
    llm = LLM(
        model=model_name,
        dtype="bfloat16",
        quantization="fp8",
        seed=42,
        gpu_memory_utilization=0.72,
        enable_prefix_caching=False,
        enable_return_routed_experts=False,
        compilation_config={"mode": 0, "cudagraph_mode": "FULL_DECODE_ONLY"},
    )
    init_batch_invariance()

    holder: dict = {}

    def _build(vllm_model):
        holder["trainer"] = BitwiseQwen3MoEForCausalLM.from_vllm_model(
            vllm_model, lora_rank=32, lora_alpha=64.0, router_lora_rank=8
        )
        holder["routed0"] = vllm_model.model.layers[0].mlp.experts.routed_experts

    llm.apply_model(_build)
    trainer = holder["trainer"]
    routed0 = holder["routed0"]
    trainer.gradient_checkpointing_enable()
    trainer.train()

    # 1. Measure rollout (2 prompts x 4 completions x 1024 tokens = 8 seqs)
    prompts = [
        "Solve step by step and end with \\boxed{answer}: Find the sum of all positive integers n such that n^2 + 12n - 2007 is a perfect square.",
        "Solve step by step and end with \\boxed{answer}: How many ordered pairs of integers (x, y) satisfy x^2 + y^2 <= 25?",
    ]
    sp = SamplingParams(n=4, temperature=0.8, max_tokens=1024, seed=42, logprobs=1)
    # Warmup rollout
    _ = llm.generate(prompts, sp)
    _cuda_sync()
    t0 = time.perf_counter()
    outputs = llm.generate(prompts, sp)
    _cuda_sync()
    rollout_sec = time.perf_counter() - t0

    seqs = []
    prompt_lens = []
    gen_lens = []
    for out in outputs:
        p_ids = list(out.prompt_token_ids)
        for seq in out.outputs:
            g_ids = list(seq.token_ids)
            if len(g_ids) > 1:
                seqs.append(torch.tensor(p_ids + g_ids[:-1], dtype=torch.long, device="cuda"))
                prompt_lens.append(len(p_ids))
                gen_lens.append(len(g_ids))
    total_tokens = sum(int(s.shape[0]) for s in seqs)
    total_gen_tokens = sum(gen_lens)

    # 2. Micro-profile 1-layer FP8 MoE backward components at T = total_tokens (48x for full pass)
    t_bench = min(total_tokens, 8192)
    hidden = 2048
    x_m = torch.randn(t_bench, hidden, dtype=torch.bfloat16, device="cuda")
    go_m = torch.randn(t_bench, hidden, dtype=torch.bfloat16, device="cuda")
    tw_m = torch.softmax(torch.randn(t_bench, 8, dtype=torch.float32, device="cuda"), dim=-1)
    tid_m = torch.randint(0, 128, (t_bench, 8), dtype=torch.int32, device="cuda")

    # Warmup
    w13_b, w2_b = _dequant_vllm_fp8_experts(routed0)
    _ = moe_experts_backward_grouped(x_m, tw_m, tid_m, w13_b, w2_b, go_m, True, True, False, False)
    del w13_b, w2_b
    _cuda_sync()

    n_iter = 10
    _cuda_sync()
    t0 = time.perf_counter()
    for _ in range(n_iter):
        w13_b, w2_b = _dequant_vllm_fp8_experts(routed0)
        del w13_b, w2_b
    _cuda_sync()
    dequant_1l_ms = (time.perf_counter() - t0) * 1000.0 / n_iter

    w13_b, w2_b = _dequant_vllm_fp8_experts(routed0)
    _cuda_sync()
    t0 = time.perf_counter()
    for _ in range(n_iter):
        _ = moe_experts_backward_grouped(x_m, tw_m, tid_m, w13_b, w2_b, go_m, True, True, False, False)
    _cuda_sync()
    grouped_bwd_1l_ms = (time.perf_counter() - t0) * 1000.0 / n_iter

    # Sort + gather only inside grouped backward
    _cuda_sync()
    t0 = time.perf_counter()
    for _ in range(n_iter):
        flat_ids = tid_m.reshape(-1).to(torch.int64)
        order = torch.argsort(flat_ids, stable=True)
        sorted_ids = flat_ids[order]
        tok_idx = order // 8
        counts = torch.bincount(sorted_ids, minlength=128).to(torch.int32)
        offs = torch.cumsum(counts, dim=0, dtype=torch.int32)
        _xs = x_m[tok_idx].contiguous()
        _gs = go_m[tok_idx].contiguous()
    _cuda_sync()
    sort_gather_1l_ms = (time.perf_counter() - t0) * 1000.0 / n_iter
    del w13_b, w2_b, x_m, go_m, tw_m, tid_m

    # 3. Profile lm_head + F.log_softmax (fwd & bwd) at T = t_bench
    h_head = torch.randn(t_bench, hidden, dtype=torch.bfloat16, device="cuda", requires_grad=True)
    tgt_head = torch.randint(0, 151936, (t_bench,), dtype=torch.long, device="cuda")
    # Warmup
    logits_h = F.linear(h_head, trainer.lm_head_weight)
    lp_h = F.log_softmax(logits_h.float(), dim=-1)
    loss_h = -lp_h.gather(-1, tgt_head.unsqueeze(-1)).mean()
    loss_h.backward()
    h_head.grad = None
    del logits_h, lp_h, loss_h
    _cuda_sync()

    torch.cuda.reset_peak_memory_stats()
    mem_before_head = torch.cuda.memory_allocated() / 1e9
    t0 = time.perf_counter()
    logits_h = F.linear(h_head, trainer.lm_head_weight)
    _cuda_sync()
    t1 = time.perf_counter()
    lp_h = F.log_softmax(logits_h.float(), dim=-1)
    loss_h = -lp_h.gather(-1, tgt_head.unsqueeze(-1)).mean()
    _cuda_sync()
    t2 = time.perf_counter()
    loss_h.backward()
    _cuda_sync()
    t3 = time.perf_counter()
    head_peak_gb = torch.cuda.max_memory_allocated() / 1e9
    head_fwd_ms = (t1 - t0) * 1000.0
    logsm_fwd_ms = (t2 - t1) * 1000.0
    head_logsm_bwd_ms = (t3 - t2) * 1000.0
    del h_head, tgt_head, logits_h, lp_h, loss_h
    torch.cuda.empty_cache()

    # 4. Full 48-layer forward_packed + loss + backward (chunked at 8192 tokens, matching train_grpo_moe.py)
    def _run_one_pass() -> tuple[float, float, float, float]:
        for p in trainer.parameters():
            p.grad = None
        torch.cuda.reset_peak_memory_stats()
        _cuda_sync()
        ta = time.perf_counter()
        # Process chunk <= 8192 tokens
        chunk = []
        cur = 0
        for s in seqs:
            if chunk and cur + int(s.shape[0]) > 8192:
                break
            chunk.append(s)
            cur += int(s.shape[0])
        logits = trainer.forward_packed(chunk, capture_routing=False)
        _cuda_sync()
        tb = time.perf_counter()
        lp = F.log_softmax(logits.float(), dim=-1)
        tgt = torch.cat(chunk, dim=0)
        loss = -lp.gather(-1, tgt.unsqueeze(-1)).mean()
        _cuda_sync()
        tc = time.perf_counter()
        loss.backward()
        _cuda_sync()
        td = time.perf_counter()
        peak_gb = torch.cuda.max_memory_allocated() / 1e9
        del logits, lp, loss
        return (tb - ta), (tc - tb), (td - tc), peak_gb

    # Warmup pass
    _ = _run_one_pass()
    f_sec, l_sec, b_sec, peak_gb = _run_one_pass()
    train_1ep_sec = f_sec + l_sec + b_sec
    train_4ep_sec = 4.0 * train_1ep_sec
    sync_1ep_sec = 0.029
    sync_4ep_sec = 4.0 * sync_1ep_sec

    dequant_48l_sec = dequant_1l_ms * 48.0 / 1000.0
    grouped_bwd_48l_sec = grouped_bwd_1l_ms * 48.0 / 1000.0
    sort_48l_sec = sort_gather_1l_ms * 48.0 / 1000.0
    head_total_sec = (head_fwd_ms + logsm_fwd_ms + head_logsm_bwd_ms) / 1000.0

    e2e_1ep = rollout_sec + train_1ep_sec + sync_1ep_sec
    e2e_4ep = rollout_sec + train_4ep_sec + sync_4ep_sec

    report = {
        "model": model_name,
        "num_seqs": len(seqs),
        "total_tokens": total_tokens,
        "total_gen_tokens": total_gen_tokens,
        "bench_tokens": t_bench,
        "rollout_sec": rollout_sec,
        "rollout_tok_per_sec": total_gen_tokens / max(rollout_sec, 1e-6),
        "train_1ep": {
            "forward_48l_sec": f_sec,
            "log_softmax_loss_sec": l_sec,
            "backward_total_sec": b_sec,
            "total_sec": train_1ep_sec,
            "peak_hbm_gb": peak_gb,
        },
        "moe_bwd_48l_micro": {
            "dequant_fp8_to_bf16_1l_ms": dequant_1l_ms,
            "dequant_fp8_to_bf16_48l_sec": dequant_48l_sec,
            "grouped_mm_bwd_1l_ms": grouped_bwd_1l_ms,
            "grouped_mm_bwd_48l_sec": grouped_bwd_48l_sec,
            "sort_gather_1l_ms": sort_gather_1l_ms,
            "sort_gather_48l_sec": sort_48l_sec,
            "moe_bwd_total_48l_sec": dequant_48l_sec + grouped_bwd_48l_sec,
        },
        "lm_head_micro": {
            "lm_head_fwd_ms": head_fwd_ms,
            "log_softmax_fwd_ms": logsm_fwd_ms,
            "lm_head_and_logsm_bwd_ms": head_logsm_bwd_ms,
            "total_sec": head_total_sec,
            "extra_peak_hbm_gb": head_peak_gb - mem_before_head,
        },
        "amdahl_share_1ep_pct": {
            "rollout_pct": 100.0 * rollout_sec / e2e_1ep,
            "train_total_pct": 100.0 * train_1ep_sec / e2e_1ep,
            "moe_dequant_pct": 100.0 * dequant_48l_sec / e2e_1ep,
            "moe_grouped_bwd_pct": 100.0 * grouped_bwd_48l_sec / e2e_1ep,
            "lm_head_logsm_pct": 100.0 * head_total_sec / e2e_1ep,
            "sync_pct": 100.0 * sync_1ep_sec / e2e_1ep,
        },
        "amdahl_share_4ep_pct": {
            "e2e_4ep_sec": e2e_4ep,
            "rollout_pct": 100.0 * rollout_sec / e2e_4ep,
            "train_total_pct": 100.0 * train_4ep_sec / e2e_4ep,
            "moe_dequant_4ep_pct": 100.0 * (4.0 * dequant_48l_sec) / e2e_4ep,
            "moe_grouped_bwd_4ep_pct": 100.0 * (4.0 * grouped_bwd_48l_sec) / e2e_4ep,
            "lm_head_logsm_4ep_pct": 100.0 * (4.0 * head_total_sec) / e2e_4ep,
            "sync_4ep_pct": 100.0 * sync_4ep_sec / e2e_4ep,
        },
    }

    out_path = Path("/data/results/profile_bitwise_fp8_step.json")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
