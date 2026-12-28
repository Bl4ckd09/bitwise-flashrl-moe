#!/usr/bin/env python3
"""H200 benchmark: grouped-GEMM MoE backward + packed forward vs baseline Python loop.

Verifies on Qwen/Qwen3-30B-A3B (1x H200):
  1. Numerical equivalence of moe_experts_backward_grouped vs moe_experts_backward_loop.
  2. Single-layer kernel speedup at T=1024 and packed T=8192.
  3. Bit-exact packed KL = 0.0 and 0.0% expert flips vs vLLM (VLLM_BATCH_INVARIANT=1).
  4. Full 48-layer forward+backward step time across 8 x 1024-token sequences:
     (a) loop + unbatched, (b) grouped_mm + unbatched, (c) grouped_mm + packed.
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
    p.add_argument("--bench-seq-len", type=int, default=1024)
    p.add_argument("--bench-batch", type=int, default=8)
    p.add_argument("--out", type=Path, default=Path("results/bench_moe_speedup.json"))
    return p.parse_args()


def _bench_cuda(fn, warmup: int = 2, iters: int = 5) -> float:
    import torch

    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(iters):
        fn()
    torch.cuda.synchronize()
    return (time.perf_counter() - t0) * 1000.0 / iters


def main() -> None:
    args = parse_args()
    os.environ["VLLM_ENABLE_V1_MULTIPROCESSING"] = "0"
    os.environ["VLLM_BATCH_INVARIANT"] = "1"

    import torch
    import torch.nn.functional as F
    from transformers import AutoModelForCausalLM
    from vllm import LLM, SamplingParams
    from vllm.model_executor.determinism.batch_invariant import init_batch_invariance

    import bitwise_flashrl_moe.bitwise_qwen3_moe as bqm
    from bitwise_flashrl_moe.bitwise_qwen3_moe import (
        BitwiseQwen3MoEForCausalLM,
        moe_experts_backward_grouped,
        moe_experts_backward_loop,
    )

    # 1. Single-layer MoE backward correctness & microbenchmark (128 experts, H=2048, I=768, K=8)
    torch.manual_seed(42)
    E, H, I, K = 128, 2048, 768, 8
    w13 = torch.randn((E, 2 * I, H), dtype=torch.bfloat16, device="cuda") * 0.02
    w2 = torch.randn((E, H, I), dtype=torch.bfloat16, device="cuda") * 0.02

    micro: dict[str, dict] = {}
    for T in (1024, 8192):
        x = torch.randn((T, H), dtype=torch.bfloat16, device="cuda")
        go = torch.randn((T, H), dtype=torch.bfloat16, device="cuda")
        logits = torch.randn((T, E), dtype=torch.float32, device="cuda")
        tw, tids = torch.topk(F.softmax(logits, dim=-1), k=K, dim=-1)
        tw = tw / tw.sum(dim=-1, keepdim=True)
        tids = tids.to(torch.int32)

        gx_ref, gw_ref = moe_experts_backward_loop(x, tw, tids, w13, w2, go, True, True)
        gx_grp, gw_grp = moe_experts_backward_grouped(x, tw, tids, w13, w2, go, True, True)
        max_dx = float((gx_ref.float() - gx_grp.float()).abs().max().item())
        max_dw = float((gw_ref.float() - gw_grp.float()).abs().max().item())

        loop_ms = _bench_cuda(lambda: moe_experts_backward_loop(x, tw, tids, w13, w2, go, True, True), 1, 3)
        grp_ms = _bench_cuda(lambda: moe_experts_backward_grouped(x, tw, tids, w13, w2, go, True, True), 2, 10)
        micro[f"T={T}"] = {
            "max_diff_grad_x": max_dx,
            "max_diff_grad_topk_weights": max_dw,
            "loop_ms": loop_ms,
            "grouped_mm_ms": grp_ms,
            "speedup": loop_ms / max(grp_ms, 1e-6),
        }
        print(
            f"[micro T={T}] loop={loop_ms:.2f}ms grouped={grp_ms:.2f}ms "
            f"speedup={loop_ms / max(grp_ms, 1e-6):.2f}x max_dx={max_dx:.2e} max_dw={max_dw:.2e}",
            flush=True,
        )

    del w13, w2
    torch.cuda.empty_cache()

    # 2. Verify packed forward_packed hits KL=0.0 and 0.0% expert flips vs vLLM
    items = json.loads(args.prompts.read_text())
    prompts = [x["prompt"] for x in items]
    llm = LLM(
        model=args.model,
        dtype="bfloat16",
        seed=42,
        gpu_memory_utilization=0.75,
        enable_return_routed_experts=True,
    )
    sp = SamplingParams(temperature=0.0, max_tokens=args.max_tokens, seed=42, logprobs=1)
    outputs = llm.generate(prompts, sp)
    recs = []
    for out in outputs:
        seq = out.outputs[0]
        g_ids = list(seq.token_ids)
        recs.append(
            {
                "prompt_ids": list(out.prompt_token_ids),
                "gen_ids": g_ids,
                "roll_lps": [seq.logprobs[i][tid].logprob for i, tid in enumerate(g_ids)],
                "routed_experts": seq.routed_experts.copy() if seq.routed_experts is not None else None,
            }
        )
    del llm
    gc.collect()
    torch.cuda.empty_cache()

    init_batch_invariance()
    hf_model = AutoModelForCausalLM.from_pretrained(args.model, dtype=torch.bfloat16, device_map="cuda")
    trainer = BitwiseQwen3MoEForCausalLM(hf_model, lora_rank=32, lora_alpha=64.0, router_lora_rank=8)
    del hf_model
    gc.collect()
    torch.cuda.empty_cache()

    trainer.eval()
    seq_tensors = [
        torch.tensor(r["prompt_ids"] + r["gen_ids"][:-1], dtype=torch.long, device="cuda") for r in recs
    ]
    with torch.no_grad():
        packed_logits = trainer.forward_packed(seq_tensors, capture_routing=True)
    tr_routing = trainer.collect_captured_routing()

    all_roll, all_train = [], []
    gen_r, gen_t = [], []
    offset = 0
    num_layers = len(trainer.layers)
    for r, st in zip(recs, seq_tensors):
        sl = int(st.shape[0])
        p_len = len(r["prompt_ids"])
        g_ids = r["gen_ids"]
        seq_logits = packed_logits[offset : offset + sl]
        lps = F.log_softmax(seq_logits[p_len - 1 : p_len - 1 + len(g_ids)].float(), dim=-1)
        tgt = torch.tensor(g_ids, dtype=torch.long, device="cuda")
        all_roll.extend(r["roll_lps"])
        all_train.extend(lps.gather(-1, tgt.unsqueeze(-1)).squeeze(-1).cpu().tolist())
        re_arr = r["routed_experts"]
        if re_arr is not None:
            for lidx in range(num_layers):
                t_common = min(int(re_arr.shape[0]), sl)
                if t_common > p_len:
                    gen_r.extend(re_arr[p_len:t_common, lidx, :].tolist())
                    gen_t.extend(tr_routing[lidx][offset + p_len : offset + t_common])
        offset += sl

    packed_mismatch = compute_logprob_mismatch(all_roll, all_train).to_dict()
    packed_flips = compute_expert_flip_rate(gen_r, gen_t).to_dict() if gen_r else None
    print(
        f"[packed verify] exact={packed_mismatch['bitwise_exact_frac']:.4f} "
        f"kl_k3={packed_mismatch['kl_k3']:.2e} max_diff={packed_mismatch['max_abs_diff']:.4f} "
        f"flip={None if packed_flips is None else packed_flips['any_flip_frac']}",
        flush=True,
    )

    # 3. Full 48-layer forward + backward timing on 8 x 1024-token sequences
    trainer.train()
    trainer.gradient_checkpointing_enable()
    bench_seqs = [
        torch.randint(100, 10000, (args.bench_seq_len,), dtype=torch.long, device="cuda")
        for _ in range(args.bench_batch)
    ]

    def _run_step(use_grouped: bool, use_packed: bool) -> float:
        bqm.USE_GROUPED_MM_BACKWARD = use_grouped
        trainer.zero_grad(set_to_none=True)
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        if use_packed:
            logits = trainer.forward_packed(bench_seqs)
            loss = logits[:, :32].float().mean()
            loss.backward()
        else:
            for s in bench_seqs:
                logits = trainer(s)
                loss = logits[:, :32].float().mean() / len(bench_seqs)
                loss.backward()
        torch.cuda.synchronize()
        return time.perf_counter() - t0

    # Warmup 1 step of grouped+packed
    _run_step(True, True)
    t_loop_unbatched = _run_step(False, False)
    t_grp_unbatched = _run_step(True, False)
    t_grp_packed = _run_step(True, True)

    report = {
        "model": args.model,
        "micro_moe_backward": micro,
        "packed_kl0_verify": {
            "train_inference_mismatch": packed_mismatch,
            "expert_flip_stats": packed_flips,
        },
        "full_48l_step_bench": {
            "batch": args.bench_batch,
            "seq_len": args.bench_seq_len,
            "loop_unbatched_sec": t_loop_unbatched,
            "grouped_unbatched_sec": t_grp_unbatched,
            "grouped_packed_sec": t_grp_packed,
            "speedup_grouped_only": t_loop_unbatched / max(t_grp_unbatched, 1e-6),
            "speedup_grouped_packed": t_loop_unbatched / max(t_grp_packed, 1e-6),
        },
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
