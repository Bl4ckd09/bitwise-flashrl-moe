# bitwise-flashrl-moe

Single-H200 benchmark and differentiable LoRA GRPO trainer for sparse Mixture-of-Experts RL on `Qwen/Qwen3-30B-A3B` (30.5B total parameters, 3.3B active, 48 layers, 128 experts, top-8 routing).

This repo ports the dense [bitwise-flashrl](https://github.com/Bl4ckd09/bitwise-flashrl) stack to sparse MoE and adds 48-layer expert routing-flip measurement, Routing Replay, Hopper grouped-GEMM MoE backward, zero-copy shared GPU weights, and FP8 bitwise-exact RL (`bitwise_fp8`). Every number below was measured on Modal 1x H200 (141 GB) with `vllm 0.36.0` and `transformers 5.27.1`.

## Summary of Findings

1. Stock HF vs vLLM flips 22.4% of MoE routing decisions even in BF16. Across 97,920 generated token-layer routing slots on `Qwen3-30B-A3B`, stock Hugging Face BF16 disagrees with vLLM on at least one top-8 expert 22.4% of the time (rising from 12.0% in layers 0-11 to 28.5% in layers 24-35). Under online FP8 (`flashrl_fp8`), expert flips jump to 47.8% (50.4% in layers 24-35) and greedy BS=1 vs BS=8 decoding diverges (`tokens_match_exact = false`).
2. `BitwiseQwen3MoEForCausalLM` hits 0.0% expert flips and `KL = 0.0` across 48 layers. Matching vLLM's batch-invariant RMSNorm, fused QKV, RoPE, Hopper FA3 (`fa_version=3`), `GateLinear`, `fused_topk`, and `fused_experts` kernels produces 100.0% bit-exact logprobs (`kl_k3 = 0.0`, `max|Δlogp| = 0.0`) and 0.0% expert flips across all 3 GRPO seeds (120 steps total) with 0.01s live LoRA sync.
3. Routing Replay cuts FP8 MoE train-inference KL by 44% at zero speed cost. Passing vLLM's native `routed_experts` (`enable_return_routed_experts=True`) into the trainer eliminates all 42.5% FP8 expert flips (`0.0%`) and lowers 3-seed mean `kl_k3` from `4.24e-3` to `2.37e-3` while keeping the 1.57x FP8 rollout speedup (`1196 tok/s` vs `761 tok/s`).
4. Grouped-GEMM backward plus packed batching speeds up the 48-layer train step by 17.65x. Replacing the 128-expert Python backward loop with Hopper `torch._grouped_mm` and packing all 8 trajectories via `cu_seqlens` varlen FA3 cuts 48-layer forward + backward time (`8 x 1024` tokens) from `18.21s` to `1.03s` while preserving 100.0% bit-exact `KL = 0.0` and 0.0% expert flips.
5. Zero-copy shared GPU weights and co-resident HBM speed up end-to-end GRPO by 3.55x to 3.96x. Aliasing vLLM's GPU weights directly removes CPU offload and sleep-mode PCIe copies, dropping 1024-token step time from `44.8s` to `12.6s` (BF16 `bitwise`), `41.0s` to `10.5s` (`fp8_rr` with 6,144 experts syncing in `0.166s`, 40.6x faster than `6.73s`), and `11.3s` in `bitwise_fp8`.
6. **`bitwise_fp8` hits exact `KL = 0.0` and 0.0% flips in FP8 across 100 live RL steps at 29.0 GiB model VRAM.** Wrapping vLLM's live `CutlassFp8LinearKernel` and `FusedMoEKernel` in custom autograd functions with Straight-Through Estimator (STE) BF16/grouped-GEMM backward, and disabling Inductor norm fusion while keeping `FULL_DECODE_ONLY` CUDA graphs, sustains `kl_k3 = 0.0` and `0.0%` flips at `948.6 tok/s` (`11.3s/step`, `0.029s` live FP8 sync) and lifts fair BF16 MATH-500 accuracy from 34.7% to 50.7% (+16.0 pts, 1 seed `s42`).
7. Unfreezing all 6,144 experts (`expert_lora_rank=8`) over 100 steps pushes BF16 `bitwise` to 55.3% (+20.7 pts over 34.7% base), and raising `max_tokens` to 2048 with Dr. GRPO lifts the base model to 45.3% (+10.6 pts) and both `bitwise` and `fp8_rr` to 52.7% after 60 steps.

## Phase 1 Static Mismatch, Batch Invariance, and 48-Layer Routing Flips

Measured on 8 math prompts x 256 generated tokens (`2,048` generated tokens, `97,920` generated token-layer routing slots across all 48 layers) using `scripts/check_moe_mismatch.py`.

| Mode (`Qwen3-30B-A3B`, 1x H200) | Rollout tok/s | BS=1 vs BS=8 Exact | Train-Inf `kl_k3` | `max\|Δlogp\|` | Top-8 Expert Flip Rate (gen) | Layers 0-11 to 24-35 |
|---|---:|---:|---:|---:|---:|---:|
| `baseline` (BF16) | 921.5 | 38.3% | 5.17e-4 | 0.449 | 22.4% | 12.0% to 28.5% |
| `bitwise` (BF16, `VLLM_BATCH_INVARIANT=1`) | 614.8 | 100.0% (`0.0`) | 5.48e-4 | 0.342 | 21.8% | 12.0% to 27.2% |
| `flashrl_fp8` (FP8) | 1101.4 | 9.0% (diverged) | 2.42e-3 | 2.419 | 47.8% | 42.5% to 50.4% |
| `bitwise_fp8` (FP8, `VLLM_BATCH_INVARIANT=1`) | 705.7 | 100.0% (`0.0`) | 1.84e-3 | 0.989 | 46.4% | 41.5% to 48.6% |

![Routing flips by depth](results/charts/moe_routing_flips_by_depth.png)

## Phase 2 Differentiable `BitwiseQwen3MoEForCausalLM`

`src/bitwise_flashrl_moe/bitwise_qwen3_moe.py` aligns every forward kernel to vLLM under `VLLM_BATCH_INVARIANT=1`:

- `rms_norm_batch_invariant` for input, post-attention, final, and Q/K norms
- Fused QKV projection with algebraically merged LoRA (`W_eff = W_base + (alpha/r) * (B @ A)`)
- `vllm._custom_ops.rotary_embedding` with vLLM's `cos_sin_cache` layout
- Paged `flash_attn_varlen_func` (`block_size=16`, `num_splits=1`, `fa_version=3`)
- Batch-invariant `GateLinear` + `fused_topk` (or `forced_routed_experts` for Routing Replay)
- `vllm.model_executor.layers.fused_moe.fused_moe.fused_experts` with an exact analytical backward pass through all 128 experts for attention (`q/k/v/o`), router (`mlp.gate`), and optional expert (`w13`/`w2`) LoRA parameters

Verification on `Qwen/Qwen3-30B-A3B` (`scripts/verify_bitwise_moe.py`, 1x H200, 125.6s):

| Trainer vs vLLM (`VLLM_BATCH_INVARIANT=1`) | Exact Logprobs (2,048 tok) | `kl_k3` / `max\|Δlogp\|` | Top-8 Expert Flip Rate (97,920 slots) | Backward Check |
|---|---:|---:|---:|---|
| Stock HF BF16 | 46.7% | 5.48e-4 / 0.342 | 21.8% | n/a |
| `BitwiseQwen3MoEForCausalLM` | 100.0% | 0.0 / 0.0 | 0.0% | 480/480 finite, 48/48 router `lora_B` nonzero |

## Phase 3 + 4 3-Seed MATH-500 LoRA GRPO and Fair BF16 Eval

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

Replacing the sequential 128-expert Python backward loop with zero-sync Hopper CUTLASS `torch._grouped_mm` (computing `grad_x`, `grad_topk_weights`, `grad_w13`, and `grad_w2` with `max_diff_grad_w13 = 0.0` and `max_diff_grad_w2 = 0.0`) and packing all active trajectories into a single `forward_packed` varlen FA3 pass speeds up training by 17.65x on 1x H200 (`scripts/bench_moe_speedup.py`):

| Benchmark (`Qwen3-30B-A3B`, 1x H200) | Before | After | Speedup / Exactness |
|---|---:|---:|---|
| 1-layer MoE backward (`T=1024`) | 53.92 ms | 1.74 ms | 30.94x (`max_dw=0.0`, `max_dx=7.8e-3`) |
| 1-layer MoE backward (`T=8192`) | 54.81 ms | 6.63 ms | 8.26x (`max_dw=0.0`, `max_dx=7.8e-3`) |
| Full 48L fwd+bwd (`8 x 1024` tok, grouped only) | 18.21 s | 3.73 s | 4.88x |
| Full 48L fwd+bwd (`8 x 1024` tok, grouped + packed) | 18.21 s | 1.03 s | 17.65x |
| Packed 8-seq verify vs vLLM (`VLLM_BATCH_INVARIANT=1`) | n/a | 100.0% exact | `kl_k3=0.0`, `max_diff=0.0`, `flip=0.0%` |

## 100-Step Expert-LoRA Ablation (All 6,144 Experts Unfrozen)

With `--expert-lora-rank 8` adding `315M` trainable expert LoRA parameters across all 48 layers x 128 experts (plus layer-by-layer in-place BF16 and FP8 expert weight sync in ~6.7s per step in sleep mode), 100 GRPO steps on MATH-500 (`seed=42`, `max_tokens=1024`, fair BF16 eval `n=150`) produced the following results:

| Mode (`expert_lora_rank=8`, 100 steps, `s42`, 1x H200) | Rollout tok/s | Mean `kl_k3` / `max\|Δlogp\|` | Expert Flip Rate | Fair BF16 MATH-500 (`n=150`, base 34.7%) | Boxed Frac |
|---|---:|---:|---:|---:|---:|
| `bitwise` (BF16, `VLLM_BATCH_INVARIANT=1`) | 751.1 | 0.0 / 0.0 | 0.0% | 55.3% (83/150, +20.7) | 70.7% |
| `fp8_tis` (FP8 + TIS clip 2.0) | 1187.7 (1.58x) | 3.44e-3 / 8.08 | 43.9% | 54.0% (81/150, +19.3) | 66.7% |
| `fp8_no_tis` (FP8, unclipped) | 1142.1 (1.52x) | 3.26e-3 / 9.00 | 44.2% | 51.3% (77/150, +16.7) | 62.7% |
| `fp8_rr` (FP8 + Routing Replay + TIS) | 1162.4 (1.55x) | 1.93e-3 / 3.14 | 0.0% | 49.3% (74/150, +14.7) | 62.7% |

This 100-step sweep is a single seed (`s42`) on `n=150`, so small accuracy gaps sit within single-seed variance. On the systems side, `bitwise` maintained exact `kl_k3 = 0.0` and 0.0% expert flips across all 100 live updates of all 6,144 experts, and `fp8_rr` cut FP8 KL by 44% and `max|Δlogp|` by 65% (`9.00` to `3.14`) at zero speed penalty.

![Speedup and 100-step Expert-LoRA](results/charts/moe_speedup_and_exp_lora.png)

## Zero-Copy Shared GPU Weights and Bitwise FP8 (`KL = 0.0` in FP8)

Once grouped-GEMM + packed batching cut the 48-layer train pass to `1.03s`, vLLM sleep-mode CPU offload and PCIe weight copies accounted for roughly 80% of wall-clock time (`41-45s/step`). `BitwiseQwen3MoEForCausalLM.from_vllm_model` eliminates that bottleneck by aliasing vLLM's live GPU weight buffers directly (cloning only the `1.6 GB` attention + router base weights) or keeping FP8 vLLM and the BF16 trainer co-resident in 141 GB H200 HBM when `expert_lora_rank=8` is enabled.

To eliminate the remaining `1.93e-3` FP8 quantization KL without giving up FP8 speed or VRAM savings, `bitwise_fp8` runs vLLM's live `CutlassFp8LinearKernel` and `FusedMoEKernel` directly inside custom `torch.autograd.Function`s (`_BitwiseFP8QKVFn`, `_BitwiseFP8LinearFn`, `_BitwiseFP8MoEExpertsFn`) with Straight-Through Estimator (STE) BF16 and `torch._grouped_mm` backward. Setting `compilation_config={"mode": 0, "cudagraph_mode": "FULL_DECODE_ONLY"}` stops Inductor from fusing `RMSNorm` by 1 ULP while preserving CUDA-graph decode speed.

| Configuration (`max_tokens=1024`, 1x H200, `s42`) | Step Time | Sync Time | Rollout tok/s | Mean `kl_k3` | Flip % | Model VRAM |
|---|---:|---:|---:|---:|---:|---:|
| `bitwise` BF16 sleep (`exp=8`, 100s) | 44.8s | 6.42s | 751.1 | 0.0 | 0.0% | 61 GiB (offloaded) |
| `fp8_rr` FP8 sleep (`exp=8`, 100s) | 41.0s | 6.73s | 1162.4 | 1.93e-3 | 0.0% | 29 + 61 GiB (offloaded) |
| `bitwise` BF16 zero-copy (`exp=0`, 10s) | 12.6s (3.55x) | 0.013s | 758.3 | 0.0 | 0.0% | 61 GiB shared |
| `fp8_rr` co-resident (`exp=8`, 10s) | 10.5s (3.90x) | 0.166s (40.6x) | 1159.1 | 2.58e-3 | 0.0% | 29 + 61 GiB HBM |
| `bitwise_fp8` zero-copy STE (`exp=0`, 100s) | 11.3s (3.96x) | 0.029s | 948.6 | 0.0 | 0.0% | 29.0 GiB shared |

Across all 100 live GRPO steps of `bitwise_fp8` (`seed=42`, `max_tokens=1024`), `kl_k3` stayed `0.0`, `max|Δlogp|` stayed `0.0`, and expert flips stayed `0.0%` through every STE LoRA update and live `0.029s` FP8 re-quantization sync. On the held-out fair BF16 MATH-500 eval (`n=150`, `max_tokens=1024`), `bitwise_fp8` reached 50.7% (76/150, +16.0 pts over 34.7% base, `boxed_frac=62.7%`) using 29.0 GiB of model weights (small enough to fit on a single 80 GB H100).

## 2048-Token Dr. GRPO (`max_tokens=2048`)

At `max_tokens=1024`, roughly 29% to 44% of MATH-500 chains truncated before `\boxed{}`. Adding `--loss-type dr_grpo` (removing per-group advantage std normalization and normalizing loss by fixed `max_tokens`) plus `8192`-token packed micro-batching enabled 60-step 2048-token runs on 1x H200 (`seed=42`, fair BF16 eval `n=150`, `max_tokens=2048`):

| Mode (60 steps, `max_tokens=2048`, `s42`, 1x H200) | BF16 Acc (`n=150`) | Boxed Frac | Mean `kl_k3` | Flip % | Step / Sync |
|---|---:|---:|---:|---:|---:|
| Base (`Qwen3-30B-A3B`) | 45.3% (68/150) | 56.0% | n/a | n/a | n/a |
| `bitwise` zero-copy (`exp=0`) | 52.7% (+7.3) | 64.7% | 0.0 | 0.0% | 25.4s / 0.013s |
| `fp8_rr` co-resident (`exp=8`) | 52.7% (+7.3) | 66.7% | 1.83e-3 | 0.0% | 19.7s / 0.166s |
| `fp8_tis` co-resident (`exp=8`) | 50.0% (+4.7) | 60.7% | 3.14e-3 | 44.5% | 19.8s / 0.174s |

Raising the generation budget to 2048 lifted the base model by 10.6 pts (34.7% to 45.3%), and both `bitwise` and `fp8_rr` gained another 7.3 pts to 52.7% (1 seed `s42`, so the 2.7-point gap over `fp8_tis` is directional). Accuracy stayed below the 100-step 1024-token `bitwise` peak (55.3%) because 60 steps of Dr. GRPO at `lr=2e-5` without std normalization takes smaller update steps, and Qwen3 `<think>` chains still average 1,951/2,048 tokens (`boxed_frac=64.7%`).

![Zero-copy, Bitwise FP8, and 2048 Dr. GRPO](results/charts/moe_zero_copy_and_bitwise_fp8.png)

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

Verify Phase 2 (`KL = 0.0` and `0.0%` expert flips in BF16 or FP8):

```bash
modal-pick run modal_app.py --verify-bitwise
modal-pick run modal_app.py --verify-bitwise-fp8
```

Run GRPO (zero-copy `bitwise` or `bitwise_fp8`, co-resident `fp8_rr` with `--expert-lora-rank 8`, or `--loss-type dr_grpo --max-tokens 2048`) and fair BF16 eval:

```bash
modal-pick run modal_app.py --train-grpo --grpo-mode bitwise_fp8 --seed 42 \
  --steps 100 --max-tokens 1024 --prompts-per-step 2 --group-size 4 --eval-samples 0
modal-pick run modal_app.py --train-grpo --grpo-mode fp8_rr --seed 42 \
  --steps 60 --max-tokens 2048 --loss-type dr_grpo --expert-lora-rank 8 --eval-samples 0
modal-pick run modal_app.py --eval-bf16 --eval-samples 150 --max-tokens 1024
modal-pick run modal_app.py --bench-speedup
```

Regenerate charts from saved JSONs:

```bash
python3 scripts/plot_results.py
```

## Repo Layout

- `src/bitwise_flashrl_moe/bitwise_qwen3_moe.py`: Differentiable batch-invariant Qwen3-MoE LoRA trainer (BF16 and zero-copy FP8 STE, grouped-GEMM backward, Routing Replay)
- `src/bitwise_flashrl_moe/metrics.py`: Logprob mismatch (`kl_k1`, `kl_k3`, IS ratios) and top-k expert flip metrics
- `src/bitwise_flashrl_moe/grpo.py`: Verifiable math reward, GRPO and Dr. GRPO advantages, and FlashRL TIS loss
- `scripts/check_moe_mismatch.py`: Phase 1 static mismatch, BS=1 vs BS=8 invariance, and 48-layer routing flip audit
- `scripts/verify_bitwise_moe.py`: Phase 2 BF16 `KL = 0.0`, `0.0%` flip, and backward gradient verifier
- `scripts/verify_bitwise_fp8_moe.py`: Phase 2 FP8 `KL = 0.0` and per-layer routing flip diagnostic
- `scripts/train_grpo_moe.py`: Single-H200 LoRA GRPO loop with zero-copy BF16/FP8, co-resident HBM, and live FP8 sync
- `scripts/eval_moe_bf16.py`: Single-load deterministic BF16 evaluator for base + saved attention/router/expert LoRA checkpoints
- `scripts/bench_moe_speedup.py`: Grouped-GEMM backward + packed batching microbenchmark and 48-layer speedup check
- `scripts/verify_expert_lora.py`: Numerical check of grouped-GEMM `grad_w13`/`grad_w2` and vLLM FP8 expert layout inspector
- `scripts/plot_results.py`: Generates all 4 charts under `results/charts/`
- `modal_app.py`: Modal 1x H200 entrypoints for all phases
- `tests/`: Unit tests for metrics, GRPO/Dr. GRPO/TIS loss, zero-copy pointer aliasing, and FP8 STE autograd
