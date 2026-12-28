# bitwise-flashrl-moe

Single-H200 benchmark and differentiable LoRA GRPO trainer for sparse Mixture-of-Experts RL on `Qwen/Qwen3-30B-A3B` (30.5B total parameters, 3.3B active, 48 layers, 128 experts, top-8 routing).

This repo ports the dense [bitwise-flashrl](https://github.com/Bl4ckd09/bitwise-flashrl) stack to sparse MoE and adds 48-layer expert routing-flip measurement plus Routing Replay. Every number below was measured on Modal 1x H200 (141 GB) with `vllm 0.36.0` and `transformers 5.27.1`.

## Summary of Findings

1. **Stock HF vs vLLM flips 22.4% of MoE routing decisions even in BF16.** Across 97,920 generated token-layer routing slots on `Qwen3-30B-A3B`, stock Hugging Face BF16 disagrees with vLLM on at least one top-8 expert 22.4% of the time (rising from 12.0% in layers 0-11 to 28.5% in layers 24-35). Under online FP8 (`flashrl_fp8`), expert flips jump to 47.8% (50.4% in layers 24-35) and greedy BS=1 vs BS=8 decoding diverges (`tokens_match_exact = false`).
2. **`BitwiseQwen3MoEForCausalLM` hits 0.0% expert flips and `KL = 0.0` across 48 layers.** Matching vLLM's batch-invariant RMSNorm, fused QKV, RoPE, Hopper FA3 (`fa_version=3`), `GateLinear`, `fused_topk`, and `fused_experts` kernels produces 100.0% bit-exact logprobs (`kl_k3 = 0.0`, `max|Δlogp| = 0.0`) and 0.0% expert flips across all 3 GRPO seeds (120 steps total) with 0.01s live LoRA sync.
3. **Routing Replay cuts FP8 MoE train-inference KL by 44% at zero speed cost.** Passing vLLM's native `routed_experts` (`enable_return_routed_experts=True`) into the trainer eliminates all 42.5% FP8 expert flips (`0.0%`) and lowers 3-seed mean `kl_k3` from `4.24e-3` to `2.37e-3` while keeping the 1.57x FP8 rollout speedup (`1196 tok/s` vs `761 tok/s`).
4. **Grouped-GEMM backward + packed batching speeds up the 48-layer train step by 17.65x.** Replacing the 128-expert Python backward loop with Hopper `torch._grouped_mm` and packing all 8 trajectories via `cu_seqlens` varlen FA3 cuts 48-layer forward + backward time (`8 x 1024` tokens) from `18.21s` to `1.03s` while preserving `100.0%` bit-exact `KL = 0.0` and `0.0%` expert flips.
5. **Unfreezing all 6,144 MoE experts (`expert_lora_rank=8`) over 100 steps pushes `bitwise` to 55.3% (+20.7 pts over base).** Over 40 steps with frozen experts (3 seeds), all 4 modes sit within overlapping intervals (`41.6%` to `45.1%`). Over 100 steps with all 128 experts x 48 layers updating live (1 seed `s42`, fair BF16 eval `n=150`), `bitwise` hits `55.3%` (`boxed_frac=70.7%`, `kl_k3=0.0`, `flip=0.0%`) ahead of `fp8_tis` (`54.0%`), `fp8_no_tis` (`51.3%`), and `fp8_rr` (`49.3%`), with no FP8 collapse at `lr=2e-5`.

## Phase 1: Static Mismatch, Batch Invariance, and 48-Layer Routing Flips

Measured on 8 math prompts x 256 generated tokens (`2,048` generated tokens, `97,920` generated token-layer routing slots across all 48 layers) using `scripts/check_moe_mismatch.py`.

| Mode (`Qwen3-30B-A3B`, 1x H200) | Rollout tok/s | BS=1 vs BS=8 Exact | Train-Inf `kl_k3` | `max\|Δlogp\|` | Top-8 Expert Flip Rate (gen) | Layers 0-11 to 24-35 |
|---|---:|---:|---:|---:|---:|---:|
| `baseline` (BF16) | 921.5 | 38.3% | 5.17e-4 | 0.449 | 22.4% | 12.0% to 28.5% |
| `bitwise` (BF16, `VLLM_BATCH_INVARIANT=1`) | 614.8 | 100.0% (`0.0`) | 5.48e-4 | 0.342 | 21.8% | 12.0% to 27.2% |
| `flashrl_fp8` (FP8) | 1101.4 | 9.0% (diverged) | 2.42e-3 | 2.419 | 47.8% | 42.5% to 50.4% |
| `bitwise_fp8` (FP8, `VLLM_BATCH_INVARIANT=1`) | 705.7 | 100.0% (`0.0`) | 1.84e-3 | 0.989 | 46.4% | 41.5% to 48.6% |

![Routing flips by depth](results/charts/moe_routing_flips_by_depth.png)

## Phase 2: Differentiable `BitwiseQwen3MoEForCausalLM`

`src/bitwise_flashrl_moe/bitwise_qwen3_moe.py` aligns every forward kernel to vLLM under `VLLM_BATCH_INVARIANT=1`:

- `rms_norm_batch_invariant` for input, post-attention, final, and Q/K norms
- Fused QKV projection with algebraically merged LoRA (`W_eff = W_base + (alpha/r) * (B @ A)`)
- `vllm._custom_ops.rotary_embedding` with vLLM's `cos_sin_cache` layout
- Paged `flash_attn_varlen_func` (`block_size=16`, `num_splits=1`, `fa_version=3`)
- Batch-invariant `GateLinear` + `fused_topk` (or `forced_routed_experts` for Routing Replay)
- `vllm.model_executor.layers.fused_moe.fused_moe.fused_experts` with an exact analytical backward pass through all 128 frozen experts for both attention (`q/k/v/o`) and router (`mlp.gate`) LoRA parameters

Verification on `Qwen/Qwen3-30B-A3B` (`scripts/verify_bitwise_moe.py`, 1x H200, 125.6s):

| Trainer vs vLLM (`VLLM_BATCH_INVARIANT=1`) | Exact Logprobs (2,048 tok) | `kl_k3` / `max\|Δlogp\|` | Top-8 Expert Flip Rate (97,920 slots) | Backward Check |
|---|---:|---:|---:|---|
| Stock HF BF16 | 46.7% | 5.48e-4 / 0.342 | 21.8% | n/a |
| `BitwiseQwen3MoEForCausalLM` | 100.0% | 0.0 / 0.0 | 0.0% | 480/480 finite, 48/48 router `lora_B` nonzero |

## Phase 3 + 4: 3-Seed MATH-500 LoRA GRPO and Fair BF16 Eval

Each run trained attention LoRA (`r=32`, `alpha=64`) and router LoRA (`r=8`) for 40 GRPO steps on the first 350 problems of `HuggingFaceH4/MATH-500` (`prompts_per_step=2`, `group_size=4`, `max_tokens=1024`, `lr=2e-5`, seeds 42, 43, 44) on 1x H200 with vLLM sleep mode (`enable_sleep_mode=True`) and attention-plus-gate in-place FP8 weight sync (`0.04-0.05s` per step, leaving the 128 frozen MoE experts untouched).

To remove the 6-point FP8 serving quantization gap observed during rollout-precision eval, `scripts/eval_moe_bf16.py` loaded `Qwen/Qwen3-30B-A3B` once in deterministic BF16 (`VLLM_BATCH_INVARIANT=1`, `temperature=0.0`, `max_tokens=1024`), scored the base model (`34.7%`, 52/150), and then merged and scored all 12 saved LoRA checkpoints on the exact same 150 held-out MATH-500 test problems (`rows[350:]`).

| Mode (40 steps, 3 seeds, 1x H200) | Rollout tok/s | Mean `kl_k3` | Expert Flip Rate (48L) | Fair BF16 MATH-500 (`n=150`, base 34.7%) | Per-Seed BF16 (`s42/s43/s44`) |
|---|---:|---:|---:|---:|---|
| `bitwise` (BF16, `VLLM_BATCH_INVARIANT=1`) | 760.8 | 0.0 | 0.0% | 41.6% +/- 4.7% | 46.7 / 37.3 / 40.7 |
| `fp8_no_tis` (FP8, unclipped) | 1185.6 (1.56x) | 4.18e-3 | 42.5% | 45.1% +/- 1.7% | 45.3 / 43.3 / 46.7 |
| `fp8_tis` (FP8 + TIS clip 2.0) | 1182.0 (1.55x) | 4.24e-3 | 42.3% | 45.1% +/- 4.0% | 49.3 / 44.7 / 41.3 |
| `fp8_rr` (FP8 + Routing Replay + TIS) | 1196.4 (1.57x) | 2.37e-3 (-44%) | 0.0% | 43.8% +/- 2.7% | 43.3 / 46.7 / 41.3 |

![3-seed GRPO comparison](results/charts/moe_grpo_3seed_comparison.png)

## Grouped-GEMM MoE Backward and Packed Batching (17.65x Speedup)

Replacing the sequential 128-expert Python backward loop with zero-sync Hopper CUTLASS `torch._grouped_mm` (computing `grad_x`, `grad_topk_weights`, `grad_w13`, and `grad_w2` with `max_diff_grad_w13 = 0.0` and `max_diff_grad_w2 = 0.0`) and packing all active trajectories into a single `forward_packed` varlen FA3 pass speeds up training by **17.65x** on 1x H200 (`scripts/bench_moe_speedup.py`):

| Benchmark (`Qwen3-30B-A3B`, 1x H200) | Before | After | Speedup / Exactness |
|---|---:|---:|---|
| 1-layer MoE backward (`T=1024`) | 53.92 ms | 1.74 ms | 30.94x (`max_dw=0.0`, `max_dx=7.8e-3`) |
| 1-layer MoE backward (`T=8192`) | 54.81 ms | 6.63 ms | 8.26x (`max_dw=0.0`, `max_dx=7.8e-3`) |
| Full 48L fwd+bwd (`8 x 1024` tok, grouped only) | 18.21 s | 3.73 s | 4.88x |
| Full 48L fwd+bwd (`8 x 1024` tok, grouped + packed) | 18.21 s | 1.03 s | 17.65x |
| Packed 8-seq verify vs vLLM (`VLLM_BATCH_INVARIANT=1`) | n/a | 100.0% exact | `kl_k3=0.0`, `max_diff=0.0`, `flip=0.0%` |

## 100-Step Expert-LoRA Ablation (All 6,144 Experts Unfrozen)

With `--expert-lora-rank 8` adding `315M` trainable expert LoRA parameters across all 48 layers x 128 experts (plus layer-by-layer in-place BF16 and FP8 expert weight sync in ~6.7s per step), 100 GRPO steps on MATH-500 (`seed=42`, `max_tokens=1024`, fair BF16 eval `n=150`) produced:

| Mode (`expert_lora_rank=8`, 100 steps, `s42`, 1x H200) | Rollout tok/s | Mean `kl_k3` / `max\|Δlogp\|` | Expert Flip Rate | Fair BF16 MATH-500 (`n=150`, base 34.7%) | Boxed Frac |
|---|---:|---:|---:|---:|---:|
| `bitwise` (BF16, `VLLM_BATCH_INVARIANT=1`) | 751.1 | 0.0 / 0.0 | 0.0% | 55.3% (83/150, +20.7) | 70.7% |
| `fp8_tis` (FP8 + TIS clip 2.0) | 1187.7 (1.58x) | 3.44e-3 / 8.08 | 43.9% | 54.0% (81/150, +19.3) | 66.7% |
| `fp8_no_tis` (FP8, unclipped) | 1142.1 (1.52x) | 3.26e-3 / 9.00 | 44.2% | 51.3% (77/150, +16.7) | 62.7% |
| `fp8_rr` (FP8 + Routing Replay + TIS) | 1162.4 (1.55x) | 1.93e-3 / 3.14 | 0.0% | 49.3% (74/150, +14.7) | 62.7% |

Note that this 100-step sweep is a single seed (`s42`) on `n=150`, so small accuracy gaps sit within single-seed variance. On the systems side, `bitwise` maintained exact `kl_k3 = 0.0` and `0.0%` expert flips across all 100 live updates of all 6,144 experts, and `fp8_rr` cut FP8 KL by 44% and `max|Δlogp|` by 65% (`9.00` to `3.14`) at zero speed penalty.

![Speedup and 100-step Expert-LoRA](results/charts/moe_speedup_and_exp_lora.png)

## Reproducing

Run CPU unit tests locally:

```bash
PYTHONPATH=src pytest -v
```

Run Phase 1 static audit on Modal 1x H200:

```bash
modal-pick run modal_app.py --mode baseline
modal-pick run modal_app.py --mode bitwise
modal-pick run modal_app.py --mode flashrl_fp8
modal-pick run modal_app.py --mode bitwise_fp8
```

Verify Phase 2 (`KL = 0.0` and `0.0%` expert flips):

```bash
modal-pick run modal_app.py --verify-bitwise
```

Run Phase 3 + 4 GRPO and unified fair BF16 eval (add `--expert-lora-rank 8` to unfreeze all 6,144 experts):

```bash
modal-pick run modal_app.py --train-grpo --grpo-mode fp8_rr --seed 42 \
  --steps 40 --max-tokens 1024 --prompts-per-step 2 --group-size 4 --eval-samples 0
modal-pick run modal_app.py --eval-bf16 --eval-samples 150 --max-tokens 1024
modal-pick run modal_app.py --bench-speedup
```

Regenerate charts from saved JSONs:

```bash
python3 scripts/plot_results.py
```

## Repo Layout

- `src/bitwise_flashrl_moe/bitwise_qwen3_moe.py`: Differentiable batch-invariant Qwen3-MoE LoRA trainer with Routing Replay support
- `src/bitwise_flashrl_moe/metrics.py`: Logprob mismatch (`kl_k1`, `kl_k3`, IS ratios) and top-k expert flip metrics
- `src/bitwise_flashrl_moe/grpo.py`: Verifiable math reward, group advantages, and FlashRL TIS loss
- `scripts/check_moe_mismatch.py`: Phase 1 static mismatch, BS=1 vs BS=8 invariance, and 48-layer routing flip audit
- `scripts/verify_bitwise_moe.py`: Phase 2 `KL = 0.0`, `0.0%` flip, and backward gradient verifier
- `scripts/train_grpo_moe.py`: Single-H200 LoRA GRPO loop with vLLM sleep mode and in-place FP8 attention+gate sync
- `scripts/eval_moe_bf16.py`: Single-load deterministic BF16 evaluator for base + saved attention/router/expert LoRA checkpoints
- `scripts/bench_moe_speedup.py`: Grouped-GEMM backward + packed batching microbenchmark and 48-layer speedup check
- `scripts/verify_expert_lora.py`: Numerical check of grouped-GEMM `grad_w13`/`grad_w2` and vLLM FP8 expert layout inspector
- `scripts/plot_results.py`: Generates charts under `results/charts/`
- `modal_app.py`: Modal 1x H200 entrypoints for all phases
- `tests/`: Unit tests for metrics, GRPO/TIS loss, and BF16 LoRA merge + aggregation
