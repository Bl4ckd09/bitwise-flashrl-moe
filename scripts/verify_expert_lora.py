#!/usr/bin/env python3
"""Verify grouped-GEMM expert weight gradients (w13/w2) and inspect vLLM FP8 expert layout."""

from __future__ import annotations

import gc
import json
import os
import time


def main() -> None:
    os.environ["VLLM_ENABLE_V1_MULTIPROCESSING"] = "0"

    import torch
    import torch.nn.functional as F
    from vllm import LLM

    from bitwise_flashrl_moe.bitwise_qwen3_moe import (
        moe_experts_backward_grouped,
        moe_experts_backward_loop,
    )

    # 1. Numerical + timing check of grouped_mm weight grads (grad_w13, grad_w2)
    torch.manual_seed(42)
    E, H, I, K, T = 128, 2048, 768, 8, 2048
    w13 = torch.randn((E, 2 * I, H), dtype=torch.bfloat16, device="cuda") * 0.02
    w2 = torch.randn((E, H, I), dtype=torch.bfloat16, device="cuda") * 0.02
    x = torch.randn((T, H), dtype=torch.bfloat16, device="cuda")
    go = torch.randn((T, H), dtype=torch.bfloat16, device="cuda")
    logits = torch.randn((T, E), dtype=torch.float32, device="cuda")
    tw, tids = torch.topk(F.softmax(logits, dim=-1), k=K, dim=-1)
    tw = tw / tw.sum(dim=-1, keepdim=True)
    tids = tids.to(torch.int32)

    gx_l, gw_l, gw13_l, gw2_l = moe_experts_backward_loop(x, tw, tids, w13, w2, go, True, True, True, True)
    gx_g, gw_g, gw13_g, gw2_g = moe_experts_backward_grouped(x, tw, tids, w13, w2, go, True, True, True, True)

    grad_check = {
        "max_diff_grad_x": float((gx_l.float() - gx_g.float()).abs().max().item()),
        "max_diff_grad_tw": float((gw_l.float() - gw_g.float()).abs().max().item()),
        "max_diff_grad_w13": float((gw13_l.float() - gw13_g.float()).abs().max().item()),
        "max_diff_grad_w2": float((gw2_l.float() - gw2_g.float()).abs().max().item()),
    }
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(5):
        moe_experts_backward_grouped(x, tw, tids, w13, w2, go, True, True, True, True)
    torch.cuda.synchronize()
    grad_check["grouped_bwd_with_weights_ms"] = (time.perf_counter() - t0) * 1000.0 / 5.0
    print("[grad_check]", json.dumps(grad_check, indent=2), flush=True)

    del w13, w2, x, go, logits, tw, tids, gx_l, gw_l, gw13_l, gw2_l, gx_g, gw_g, gw13_g, gw2_g
    gc.collect()
    torch.cuda.empty_cache()

    # 2. Inspect vLLM FP8 MoE expert parameter names, shapes, dtypes, strides
    llm = LLM(
        model="Qwen/Qwen3-30B-A3B",
        dtype="bfloat16",
        quantization="fp8",
        seed=42,
        gpu_memory_utilization=0.75,
    )
    info = {}

    def _inspect(vllm_model):
        exp = vllm_model.model.layers[0].mlp.experts
        info["experts_type"] = str(type(exp))
        params = {}
        for name, p in exp.named_parameters():
            params[name] = {
                "shape": list(p.shape),
                "dtype": str(p.dtype),
                "stride": list(p.stride()),
            }
        info["params"] = params
        bufs = {}
        for name, b in exp.named_buffers():
            bufs[name] = {
                "shape": list(b.shape),
                "dtype": str(b.dtype),
                "stride": list(b.stride()),
            }
        info["buffers"] = bufs

    llm.apply_model(_inspect)
    print("[vllm_fp8_experts]", json.dumps(info, indent=2), flush=True)


if __name__ == "__main__":
    main()
