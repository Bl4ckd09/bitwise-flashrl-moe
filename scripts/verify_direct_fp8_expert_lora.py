#!/usr/bin/env python3
"""Verify Hopper grouped-GEMM direct low-rank expert LoRA dA/dB vs dense dW + bmm on H200."""

from __future__ import annotations

import json
from pathlib import Path
import torch

from bitwise_flashrl_moe.bitwise_qwen3_moe import (
    moe_experts_backward_grouped,
    moe_experts_backward_grouped_lora,
)


def bench_case(t_len: int, rank: int = 8, iters: int = 10) -> dict:
    experts, hidden, inter, top_k = 128, 2048, 768, 8
    scale = 2.0
    torch.manual_seed(42)

    x = torch.randn(t_len, hidden, dtype=torch.bfloat16, device="cuda") * 0.1
    tw = torch.softmax(torch.randn(t_len, top_k, dtype=torch.float32, device="cuda"), dim=-1)
    tids = torch.randint(0, experts, (t_len, top_k), dtype=torch.int32, device="cuda")
    w13 = torch.randn(experts, 2 * inter, hidden, dtype=torch.bfloat16, device="cuda") * 0.02
    w2 = torch.randn(experts, hidden, inter, dtype=torch.bfloat16, device="cuda") * 0.02
    go = torch.randn(t_len, hidden, dtype=torch.bfloat16, device="cuda") * 0.1

    a13 = torch.randn(experts, rank, hidden, dtype=torch.bfloat16, device="cuda") * 0.02
    b13 = torch.randn(experts, 2 * inter, rank, dtype=torch.bfloat16, device="cuda") * 0.02
    a2 = torch.randn(experts, rank, inter, dtype=torch.bfloat16, device="cuda") * 0.02
    b2 = torch.randn(experts, hidden, rank, dtype=torch.bfloat16, device="cuda") * 0.02

    def _run_dense():
        gx, gtw, gw13, gw2 = moe_experts_backward_grouped(
            x, tw, tids, w13, w2, go, need_x=True, need_w=True, need_w13=True, need_w2=True
        )
        ga13 = torch.bmm(b13.transpose(-1, -2), gw13) * scale
        gb13 = torch.bmm(gw13, a13.transpose(-1, -2)) * scale
        ga2 = torch.bmm(b2.transpose(-1, -2), gw2) * scale
        gb2 = torch.bmm(gw2, a2.transpose(-1, -2)) * scale
        return gx, gtw, ga13, gb13, ga2, gb2

    def _run_direct():
        return moe_experts_backward_grouped_lora(
            x,
            tw,
            tids,
            w13,
            w2,
            go,
            exp_A13=a13,
            exp_B13=b13,
            exp_A2=a2,
            exp_B2=b2,
            exp_scale=scale,
            need_x=True,
            need_w=True,
            need_a13=True,
            need_b13=True,
            need_a2=True,
            need_b2=True,
        )

    # Warmup + numerical comparison
    ref = _run_dense()
    got = _run_direct()
    torch.cuda.synchronize()

    names = ("grad_x", "grad_tw", "g_a13", "g_b13", "g_a2", "g_b2")
    diffs = {}
    for name, r_t, g_t in zip(names, ref, got):
        abs_diff = (r_t.float() - g_t.float()).abs()
        rel = abs_diff.max().item() / max(r_t.float().abs().max().item(), 1e-6)
        diffs[name] = {
            "max_abs": float(abs_diff.max().item()),
            "mean_abs": float(abs_diff.mean().item()),
            "rel_max": float(rel),
        }
    del ref, got
    torch.cuda.empty_cache()

    # Peak extra HBM + latency for dense
    torch.cuda.synchronize()
    base_mem = torch.cuda.memory_allocated()
    torch.cuda.reset_peak_memory_stats()
    ev0, ev1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    ev0.record()
    for _ in range(iters):
        out = _run_dense()
        del out
    ev1.record()
    torch.cuda.synchronize()
    dense_ms = ev0.elapsed_time(ev1) / iters
    dense_extra_mb = (torch.cuda.max_memory_allocated() - base_mem) / 1e6

    torch.cuda.empty_cache()
    torch.cuda.synchronize()
    base_mem = torch.cuda.memory_allocated()
    torch.cuda.reset_peak_memory_stats()
    ev0.record()
    for _ in range(iters):
        out = _run_direct()
        del out
    ev1.record()
    torch.cuda.synchronize()
    direct_ms = ev0.elapsed_time(ev1) / iters
    direct_extra_mb = (torch.cuda.max_memory_allocated() - base_mem) / 1e6

    return {
        "T": t_len,
        "rank": rank,
        "dense_ms": dense_ms,
        "direct_ms": direct_ms,
        "speedup": dense_ms / max(direct_ms, 1e-6),
        "dense_extra_mb": dense_extra_mb,
        "direct_extra_mb": direct_extra_mb,
        "mem_saved_mb": dense_extra_mb - direct_extra_mb,
        "diffs": diffs,
    }


def main() -> None:
    report = {
        "T1024_r8": bench_case(1024, rank=8),
        "T8192_r8": bench_case(8192, rank=8),
    }
    out_path = Path("/data/results/verify_direct_fp8_expert_lora.json")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
