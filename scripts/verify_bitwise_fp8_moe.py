#!/usr/bin/env python3
"""Diagnostic + verification for Bitwise FP8 Qwen3-30B-A3B (KL=0 + STE backward)."""

from __future__ import annotations

import json
import os
from pathlib import Path
import time

from bitwise_flashrl_moe.metrics import compute_expert_flip_rate, compute_logprob_mismatch


def main() -> None:
    os.environ["VLLM_ENABLE_V1_MULTIPROCESSING"] = "0"
    os.environ["VLLM_BATCH_INVARIANT"] = "1"

    import torch
    import torch.nn.functional as F
    from vllm import LLM, SamplingParams
    from vllm.model_executor.determinism.batch_invariant import init_batch_invariance

    from bitwise_flashrl_moe.bitwise_qwen3_moe import BitwiseQwen3MoEForCausalLM

    prompts = [
        "Solve step by step and end with \\boxed{answer}: What is 17 * 23?",
        "Solve step by step and end with \\boxed{answer}: Solve for x: 3x + 7 = 22.",
    ]
    t0 = time.perf_counter()

    llm = LLM(
        model="Qwen/Qwen3-30B-A3B",
        dtype="bfloat16",
        quantization="fp8",
        seed=42,
        gpu_memory_utilization=0.65,
        enforce_eager=True,
        enable_return_routed_experts=True,
    )
    init_batch_invariance()

    sp = SamplingParams(temperature=0.0, max_tokens=64, seed=42, logprobs=1)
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

    holder: dict = {}

    def _inspect_and_build(vllm_model):
        l0 = vllm_model.model.layers[0]
        qkv = l0.self_attn.qkv_proj
        routed = l0.mlp.experts.routed_experts
        holder["diag"] = {
            "qkv_qm": type(qkv.quant_method).__name__,
            "qkv_w_shape": list(qkv.weight.shape),
            "qkv_w_dtype": str(qkv.weight.dtype),
            "qkv_ws_shape": list(qkv.weight_scale.shape) if getattr(qkv, "weight_scale", None) is not None else None,
            "qkv_fp8_linear": type(getattr(qkv.quant_method, "fp8_linear", None)).__name__,
            "gate_qm": type(l0.mlp.gate.quant_method).__name__,
            "routed_qm": type(routed.quant_method).__name__,
            "routed_kernel": type(getattr(routed.quant_method, "moe_kernel", None)).__name__,
            "w13_shape": list(routed.w13_weight.shape),
            "w13_scale_shape": list(routed.w13_weight_scale.shape),
            "input_ln_type": type(l0.input_layernorm).__name__,
        }
        # Compare layer-0 input_layernorm and qkv directly between vllm_layer and trainer
        x_test = F.embedding(
            torch.tensor(recs[0]["prompt_ids"][:16], dtype=torch.long, device="cuda"),
            vllm_model.model.embed_tokens.weight,
        )
        with torch.no_grad():
            v_ln = l0.input_layernorm(x_test.clone())
            from bitwise_flashrl_moe.bitwise_qwen3_moe import _BitwiseRMSNormFn

            t_ln = _BitwiseRMSNormFn.apply(x_test.clone(), l0.input_layernorm.weight, float(vllm_model.config.rms_norm_eps))
            holder["diag"]["l0_ln_max_diff"] = float((v_ln - t_ln).abs().max().item())

            v_qkv, _ = qkv(v_ln)
            t_qkv = qkv.quant_method.apply(qkv, v_ln)
            holder["diag"]["l0_qkv_max_diff"] = float((v_qkv - t_qkv).abs().max().item())

            # Check batch invariance of qkv.quant_method.apply: 1 token vs 16 tokens
            qkv_1 = qkv.quant_method.apply(qkv, v_ln[:1])
            holder["diag"]["l0_qkv_bs1_vs_bs16_diff"] = float((qkv_1 - t_qkv[:1]).abs().max().item())

            # Check batch invariance of routed_experts: 1 token vs 16 tokens
            rl16, _ = l0.mlp.gate(v_ln)
            from vllm.model_executor.layers.fused_moe.router.fused_topk_router import fused_topk

            tw16, tid16, _ = fused_topk(v_ln, rl16, 8, True, None, "softmax")
            moe16 = routed.quant_method.apply(routed, v_ln.contiguous(), tw16, tid16, None, None)
            moe1 = routed.quant_method.apply(routed, v_ln[:1].contiguous(), tw16[:1], tid16[:1], None, None)
            holder["diag"]["l0_moe_bs1_vs_bs16_diff"] = float((moe1 - moe16[:1]).abs().max().item())

        holder["trainer"] = BitwiseQwen3MoEForCausalLM.from_vllm_model(
            vllm_model, lora_rank=32, lora_alpha=64.0, router_lora_rank=8
        )

    llm.apply_model(_inspect_and_build)
    trainer = holder["trainer"]
    trainer.eval()

    # Check per-layer flips on recs[0] (prompt tokens AND gen tokens)
    rec0 = recs[0]
    p_ids, g_ids = rec0["prompt_ids"], rec0["gen_ids"]
    full_ids = torch.tensor([p_ids + g_ids], dtype=torch.long, device="cuda")
    with torch.no_grad():
        logits0 = trainer(full_ids, capture_routing=True)[0]
    tr0 = trainer.collect_captured_routing()
    re0 = rec0["routed_experts"]
    per_layer_flips = {}
    if re0 is not None:
        p0 = len(p_ids)
        tc0 = min(re0.shape[0], len(tr0[0]))
        for lidx in [0, 1, 2, 3, 10, 24, 47]:
            per_layer_flips[f"L{lidx}_prompt"] = compute_expert_flip_rate(
                re0[:p0, lidx, :].tolist(), tr0[lidx][:p0]
            ).any_flip_frac
            per_layer_flips[f"L{lidx}_gen"] = compute_expert_flip_rate(
                re0[p0:tc0, lidx, :].tolist(), tr0[lidx][p0:tc0]
            ).any_flip_frac

    start = len(p_ids) - 1
    end = start + len(g_ids)
    lp0 = F.log_softmax(logits0[start:end].float(), dim=-1)
    tgt0 = torch.tensor(g_ids, dtype=torch.long, device="cuda")
    m0 = compute_logprob_mismatch(
        rec0["roll_lps"], lp0.gather(-1, tgt0.unsqueeze(-1)).squeeze(-1).cpu().tolist()
    ).to_dict()

    report = {
        "diag": holder["diag"],
        "rec0_mismatch": m0,
        "per_layer_flips": per_layer_flips,
        "elapsed_sec": time.perf_counter() - t0,
    }
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
