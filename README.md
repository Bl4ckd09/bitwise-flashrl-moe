# bitwise-flashrl-moe

Single-H200 benchmark and differentiable LoRA GRPO trainer for sparse Mixture-of-Experts RL on `Qwen/Qwen3-30B-A3B` (30.5B total parameters, 3.3B active, 48 layers, 128 experts, top-8 routing).

This repo ports the dense [bitwise-flashrl](https://github.com/Bl4ckd09/bitwise-flashrl) stack to sparse MoE and adds 48-layer expert routing-flip measurement, Routing Replay, Hopper grouped-GEMM MoE backward, zero-copy shared GPU weights, FP8 bitwise-exact RL (`bitwise_fp8`), and Qwen3-MoE GSPO (Group Sequence Policy Optimization). Every number below was measured on Modal 1x H200 (141 GB) with `vllm 0.36.0` and `transformers 5.27.1`.

## Summary of Findings

1. Stock HF vs vLLM flips 22.4% of MoE routing decisions even in BF16. Across 97,920 generated token-layer routing slots on `Qwen3-30B-A3B`, stock Hugging Face BF16 disagrees with vLLM on at least one top-8 expert 22.4% of the time (rising from 12.0% in layers 0-11 to 28.5% in layers 24-35). Under online FP8 (`flashrl_fp8`), expert flips jump to 47.8% (50.4% in layers 24-35) and greedy BS=1 vs BS=8 decoding diverges (`tokens_match_exact = false`).
2. `BitwiseQwen3MoEForCausalLM` hits 0.0% expert flips and `KL = 0.0` across 48 layers. Matching vLLM's batch-invariant RMSNorm, fused QKV, RoPE, Hopper FA3 (`fa_version=3`), `GateLinear`, `fused_topk`, and `fused_experts` kernels produces 100.0% bit-exact logprobs (`kl_k3 = 0.0`, `max|Δlogp| = 0.0`) and 0.0% expert flips across all 3 GRPO seeds (120 steps total) with 0.01s live LoRA sync.
3. Routing Replay cuts FP8 MoE train-inference KL by 44% at zero speed cost. Passing vLLM's native `routed_experts` (`enable_return_routed_experts=True`) into the trainer eliminates all 42.5% FP8 expert flips (`0.0%`) and lowers 3-seed mean `kl_k3` from `4.24e-3` to `2.37e-3` while keeping the 1.57x FP8 rollout speedup (`1196 tok/s` vs `761 tok/s`).
4. Grouped-GEMM backward plus packed batching speeds up the 48-layer train step by 17.65x. Replacing the 128-expert Python backward loop with Hopper `torch._grouped_mm` and packing all 8 trajectories via `cu_seqlens` varlen FA3 cuts 48-layer forward + backward time (`8 x 1024` tokens) from `18.21s` to `1.03s` while preserving 100.0% bit-exact `KL = 0.0` and 0.0% expert flips.
5. Zero-copy shared GPU weights and co-resident HBM speed up end-to-end GRPO by 3.55x to 3.96x. Aliasing vLLM's GPU weights directly removes CPU offload and sleep-mode PCIe copies, dropping 1024-token step time from `44.8s` to `12.6s` (BF16 `bitwise`), `41.0s` to `10.5s` (`fp8_rr` with 6,144 experts syncing in `0.166s`, 40.6x faster than `6.73s`), and `11.3s` in `bitwise_fp8`.
6. **`bitwise_fp8` hits exact `KL = 0.0` and 0.0% flips in FP8 across 100 live RL steps at 29.0 GiB model VRAM.** Wrapping vLLM's live `CutlassFp8LinearKernel` and `FusedMoEKernel` in custom autograd functions with Straight-Through Estimator (STE) BF16/grouped-GEMM backward, and disabling Inductor norm fusion while keeping `FULL_DECODE_ONLY` CUDA graphs, sustains `kl_k3 = 0.0` and `0.0%` flips at `948.6 tok/s` (`11.3s/step`, `0.029s` live FP8 sync) and lifts fair BF16 MATH-500 accuracy from 34.7% to 50.7% (+16.0 pts, 1 seed `s42`).
7. Unfreezing all 6,144 experts (`expert_lora_rank=8`) over 100 steps pushes BF16 `bitwise` to 55.3% (+20.7 pts over 34.7% base), and raising `max_tokens` to 2048 with Dr. GRPO lifts the base model to 45.3% (+10.6 pts) and both `bitwise` and `fp8_rr` to 52.7% after 60 steps.
8. **Matched 2x2 ablation at 2048 tokens (`exp=0`, `lr=5e-5`, 4 PPO epochs) isolates both effects: GSPO lifts standard FP8 from 36.7% to 75.3% (+38.7 pts), while `bitwise_fp8` (`KL=0.0`) rescues token PPO from 36.7% to 68.0% (+31.3 pts) and reaches 72.7% +/- 5.8% across 3 seeds on MATH-500 (`76.7 / 75.3 / 66.0%`) plus 91.6% +/- 2.7% on external GSM8K (`94.0 / 92.0 / 88.7%`) at 29.0 GiB model VRAM.** Under the earlier 1024-token off-policy stress test (`lr=8e-5`), `fp8_tis`, `fp8_rr`, and unclipped `bitwise_fp8` all collapsed to 0.0%, while 3-seed `bitwise_fp8` + GSPO averaged 57.8% +/- 13.1% (0/3 collapses).
9. **H200 Amdahl profiling ruled out custom FP8 backward kernels and unlocked a 3.46x rollout speedup plus 11.0 GiB lower peak HBM.** Profiling `bitwise_fp8` on 1x H200 showed MoE FP8-to-BF16 dequant is only 1.6% of 1-epoch E2E (4.7% of 4-epoch GSPO), while BS=8 rollout took 63.1% to 87.3% and unchunked `lm_head` + `log_softmax` added 17.4 GiB of peak HBM. Raising rollout batch size to 48 sequences with DAPO zero-variance filtering (`41.3%` filtered) and 1024-token chunked `lm_head` lifted rollout throughput from `776.5` to `2,690.5 tok/s` (`3,335 tok/s` peak), cut peak HBM from `54.2` to `43.2 GiB`, preserved exact `kl_k3 = 0.0`, and reached `74.0%` fair BF16 MATH-500 (`111/150`) in 10 steps (`s42`).
10. **Direct low-rank FP8 expert LoRA (`dA/dB` without dense `dW`) unlocked all 6,144 experts (`315M` params) inside zero-copy `bitwise_fp8` at `45.8 GiB` peak HBM (fits on 1x 80 GB H100), hitting `76.7%` fair BF16 MATH-500 (`115/150`) in 10 steps with exact `kl_k3 = 0.0`.** Adding pre-step adaptive GSPO epoch early-stopping (`target_kl=0.004`, `lr=5e-5`) cut optimizer epochs by 20% (`3.2/4`) and E2E wall time by 9.1% (`14.0` vs `15.4 min`, `3,137.3 tok/s` mean rollout) while holding `74.7%` (`112/150`).
11. **Hard external BF16 eval (`AIME24`, `AIME25`, `AMC23`, `OlympiadBench`, `n=200`, 0 overlap with MATH-500 train) confirms gains survive 4x longer budgets (`8,192` tokens).** Base `Qwen3-30B-A3B` still truncates `99.5%` of chains at `8,192` tokens (`19.5%`, `39/200`), whereas our 2048-token RL checkpoints reach `33.0%` (`66/200`, `exp8_direct_fp8_gspo`, `72.5%` on AMC23) and `31.5%` (`63/200`, `exp0_bitwise_fp8_gspo`, `30.0%` on AIME25, `6.5%` truncation, 3.6x shorter chains) vs `30.5%` (`61/200`) for `exp0_std_fp8_gspo`.
12. **Fast 6,144-expert FP8 sync, single-draw DAPO, and real 80 GB H100 portability verified end to end.** Opt-in GPU-base FP8 sync (`0.28s`, 13.3x faster than `3.71s`) plus single-draw 16-prompt DAPO (`BS=64`, `max_resample_rounds=0`) lifted H200 rollout throughput to `4,297.4 tok/s` (5.53x over BS=8) and cut 10-step E2E wall time by 25.3% (`11.5 min` vs `15.4 min`). On a real `NVIDIA H100 80GB HBM3`, pinned double-buffered CPU-base FP8 sync hit `0.32s` (11.6x faster, 0 extra GPU VRAM) and completed 10 live 4-epoch GSPO steps with all 6,144 experts unfrozen (`exp=8`) at `42.07 GiB` alloc / `64.45 GiB` reserved / `78.42 GiB` device-wide peak, `kl_k3 = 0.0`, and measured `0.0%` 48-layer expert flips.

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

## 2048-Token Reasoning (Dr. GRPO vs `bitwise_fp8` + GSPO)

At `max_tokens=1024`, roughly 29% to 44% of MATH-500 chains truncated before `\boxed{}`. Adding `--loss-type dr_grpo` (removing per-group advantage std normalization and normalizing loss by fixed `max_tokens`) plus `8192`-token packed micro-batching enabled 2048-token runs on 1x H200 (`seed=42`, fair BF16 eval `n=150`, `max_tokens=2048`):

| Mode (`max_tokens=2048`, `s42`, 1x H200) | BF16 Acc (`n=150`) | Boxed Frac | Avg Eval Tok | Mean `kl_k3` | Step / Sync |
|---|---:|---:|---:|---:|---:|
| Base (`Qwen3-30B-A3B`) | 45.3% (68/150) | 56.0% | 1,983 | n/a | n/a |
| `fp8_tis` Dr. GRPO (60s, 1 ep, `exp=8`) | 50.0% (+4.7) | 60.7% | 1,886 | 3.14e-3 | 19.8s / 0.174s |
| `fp8_rr` Dr. GRPO (60s, 1 ep, `exp=8`) | 52.7% (+7.3) | 66.7% | 1,925 | 1.83e-3 | 19.7s / 0.166s |
| `bitwise` Dr. GRPO (60s, 1 ep, `exp=0`) | 52.7% (+7.3) | 64.7% | 1,951 | 0.0 | 25.4s / 0.013s |
| `bitwise_fp8` + GSPO (40s, 4 ep, `lr=5e-5`) | 76.7% (115/150, +31.3) | 93.3% | 764 | 0.0 | 21.4s / 0.025s |

Raising the generation budget to 2048 lifted the base model by 10.6 pts (34.7% to 45.3%). With 1-epoch Dr. GRPO at `lr=2e-5`, `bitwise` and `fp8_rr` reached 52.7% while `<think>` still averaged 1,951/2,048 tokens. Switching to 4-epoch `bitwise_fp8` + GSPO (`lr=5e-5`, `gspo_clip_eps=0.1`, 14.3 min total, 29.0 GiB model VRAM) pushed fair BF16 MATH-500 to 76.7% (+31.3 pts over 2048 base, +42.0 pts over 1024 base) while cutting average eval length 2.6x (1,983 to 764 tokens) and holding exact `kl_k3 = 0.0` across all 40 steps (1 seed `s42`).

![Zero-copy, Bitwise FP8, and 2048 Dr. GRPO](results/charts/moe_zero_copy_and_bitwise_fp8.png)

## Off-Policy MoE Stress Test (GSPO vs TIS vs Routing Replay vs `bitwise_fp8`)

On-policy 1-epoch GRPO at `lr=2e-5` was too gentle to induce FP8 MoE collapse. Running 4 PPO mini-epochs per rollout batch (`--ppo-epochs 4`, `lr=8e-5`, 40 steps = 160 gradient updates, `max_tokens=1024`, `seed=42`, fair BF16 eval `n=150`) separates the algorithms cleanly:

| Mode (40 steps x 4 PPO epochs, `lr=8e-5`, `s42`) | Fair BF16 Acc (base 34.7%) | Boxed Frac | Mean `kl_k3` | Avg Eval Tok | Wall Time |
|---|---:|---:|---:|---:|---:|
| `bitwise_fp8` + GSPO (`exp=0`, `eps=0.1`) | 66.0% (99/150, +31.3) | 97.3% | 0.0 | 388 | 6.7 min |
| `fp8_no_tis` (`exp=8`, unclipped) | 62.0% (93/150, +27.3) | 86.0% | 5.02e-2 | 952 | 6.5 min |
| `fp8_gspo` (`exp=8`, GSPO `eps=0.1`) | 58.7% (88/150, +24.0) | 71.3% | 2.46e-2 | 1,024 | 7.1 min |
| `bitwise_fp8` + GRPO (`exp=0`, unclipped) | 0.0% (0/150, -34.7) | 72.7% | 0.0 | 779 | 8.0 min |
| `fp8_rr` (`exp=8`, TIS `clip=2.0`) | 0.0% (0/150, -34.7) | 3.3% | 6.06e-2 | 1,024 | 8.3 min |
| `fp8_tis` (`exp=8`, TIS `clip=2.0`) | 0.0% (0/150, -34.7) | 0.0% | 2.62e-1 | 1,024 | 8.3 min |

Two findings stand out from this 1-seed (`s42`) stress test. First, bitwise `KL = 0.0` alone does not replace PPO trust-region clipping under multi-epoch staleness. Token-level TIS (`clamp(is_ratio, max=2.0)`) lacks a PPO trust-region ceiling, so 4 mini-epochs at `lr=8e-5` drove `fp8_tis`, `fp8_rr`, and unclipped `bitwise_fp8` into collapse (`bitwise_fp8` over-optimized `\boxed{}` formatting to 72.7% while accuracy dropped to 0.0%).

Second, combining bitwise FP8 alignment (`kl_k3 = 0.0` at mini-epoch 0) with sequence-level GSPO clipping (`gspo_loss_torch`, `clip_eps=0.1` across mini-epochs 1-3) flips `bitwise_fp8` from 0.0% collapse to 66.0% on `s42` (+31.3 pts over base) in 6.7 minutes at 29.0 GiB model VRAM. Across 3 seeds (`s42/s43/s44`), `bitwise_fp8` + GSPO averaged 57.8% +/- 13.1% (`66.0 / 64.7 / 42.7%`, +23.1 pts over 34.7% base, 0/3 collapses, `kl_k3 = 0.0` on all 120 steps), raising `boxed_frac` from 43.3% to 88.2% +/- 9.7% and cutting average eval length from 1,000 to 518 tokens per problem (`388 / 761 / 405`). Multi-seed confirmation is still needed before claiming general stability for `fp8_no_tis` (62.0% on `s42` at 2x GSPO KL).

![Off-policy GSPO stress test](results/charts/moe_offpolicy_gspo_stress.png)

## Matched 2x2 Ablation and External GSM8K Transfer (`max_tokens=2048`)

To isolate how much of the 76.7% 2048-token gain came from `KL = 0.0` bitwise alignment versus sequence-level GSPO clipping, we ran a matched 2x2 ablation with identical attention + router LoRA (`exp=0`), `lr=5e-5`, 4 PPO epochs, `clip_eps=0.1`, 40 steps, and `seed=42`, comparing `bitwise_fp8` against standard FP8 and sequence-level GSPO against advantage-aware token-level PPO (`ppo_loss_torch`):

| 2x2 Cell (`max_tokens=2048`, `exp=0`, `lr=5e-5`, 4 ep, `s42`) | Fair BF16 MATH-500 (base 45.3%) | Boxed Frac | Avg Eval Tok | Mean `kl_k3` | Model VRAM |
|---|---:|---:|---:|---:|---:|
| Standard FP8 + Token PPO (`clip=0.1`) | 36.7% (55/150, -8.7) | 48.7% | 1,937 | 2.48e-3 | 90 GiB |
| `bitwise_fp8` + Token PPO (`clip=0.1`) | 68.0% (102/150, +22.7) | 86.0% | 876 | 0.0 | 29 GiB |
| Standard FP8 + GSPO (`clip=0.1`) | 75.3% (113/150, +30.0) | 92.7% | 1,249 | 2.24e-3 | 90 GiB |
| `bitwise_fp8` + GSPO (`clip=0.1`) | 76.7% (115/150, +31.3) | 93.3% | 764 | 0.0 | 29 GiB |

Under token-level PPO clipping, standard FP8 (`kl_k3 = 2.48e-3`) degrades below the 45.3% base to 36.7%, whereas `bitwise_fp8` (`kl_k3 = 0.0`) rescues token PPO by 31.3 pts to 68.0%. Under sequence-level GSPO, geometric-mean sequence ratios absorb per-token FP8 noise and lift standard FP8 to 75.3%, while `bitwise_fp8` + GSPO reaches 76.7% using 3.1x less model VRAM (29 vs 90 GiB) and 1.6x shorter reasoning chains (764 vs 1,249 tokens).

Replicating `bitwise_fp8` + GSPO across 3 seeds (`s42/s43/s44`, 120 total steps, `kl_k3 = 0.0` throughout) gave 72.7% +/- 5.8% on MATH-500 (`76.7 / 75.3 / 66.0%`, `boxed=93.8% +/- 0.4%`, 734 avg tokens, 0/3 collapses). On the locked external `openai/gsm8k` test set (`n=150`, `max_tokens=1024`, zero GSM8K training), the same 3 checkpoints jumped from 44.7% base to 91.6% +/- 2.7% (`94.0 / 92.0 / 88.7%`, 100.0% boxed on all 3 seeds, 261 vs 1,003 avg tokens).

![Matched 2x2 ablation and 3-seed transfer](results/charts/moe_2x2_ablation_2048.png)

## H200 Amdahl Profile, Batched DAPO Sampling, and Chunked `lm_head`

Before writing custom FP8-native MoE backward kernels, `scripts/profile_bitwise_fp8_step.py` profiled every stage of a `bitwise_fp8` step on 1x H200 (`8 seqs`, `8,192` generated tokens, `1,024.4 tok/s`):

| Stage (`Qwen3-30B-A3B`, 1x H200) | 1-Epoch s/step (%) | 4-Epoch GSPO s/step (%) | Key Observation |
|---|---:|---:|---|
| Rollout (`llm.generate`, BS=8) | 8.00s (87.3%) | 8.00s (63.1%) | Primary bottleneck (742k KV cache mostly idle) |
| MoE FP8-to-BF16 dequant (48L) | 0.15s (1.6%) | 0.60s (4.7%) | 3.12 ms/layer (too small to justify custom kernel) |
| MoE `torch._grouped_mm` bwd (48L) | 0.32s (3.5%) | 1.27s (10.1%) | 6.63 ms/layer (sort/gather 0.42 ms/layer) |
| `lm_head` + `log_softmax` (fwd+bwd) | 0.03s (0.3%) | 0.12s (0.9%) | +17.4 GiB extra peak HBM (54.2 GiB total) |
| Attn, norm, recompute, sync | 0.67s (7.3%) | 2.68s (21.2%) | Forward 48L is 0.21s, live FP8 sync is 0.03s |

Because rollout dominated E2E time and unchunked `lm_head` dominated activation HBM, we targeted both directly. Adding `chunked_lm_head_logprobs` (`--lm-head-chunk-size 1024`, computing logits only on generated tokens via checkpointed 1024-token slices) and DAPO dynamic zero-variance filtering (`--dapo-dynamic-sampling --dapo-oversample-factor 1.5`, 48 sequences per vLLM call keeping 32 active sequences per step) produced the following 2048-token `bitwise_fp8` + GSPO comparison on `s42`:

| Config (`bitwise_fp8` + GSPO, 2048 tok, `s42`) | Rollout tok/s | Peak HBM | `kl_k3` | Wall Time (Rollouts) | Fair BF16 MATH-500 (`n=150`) |
|---|---:|---:|---:|---|---:|
| Baseline BS=8, 40 steps, unchunked | 776.5 | 54.2 GiB | 0.0 | 14.3 min (320 total) | 76.7% (3-seed 72.7%) |
| Batched BS=48 + DAPO + chunked `lm_head`, 10 steps | 2,690.5 (3.46x) | 43.2 GiB | 0.0 | 13.1 min (540 gen / 304 active) | 74.0% (111/150, +28.7) |

On 0-resample steps, batched FP8 decode reached `3,221` to `3,335 tok/s` (4.29x over BS=8), shifting the H200 out of memory-bandwidth-bound decode (`37-39%` rollout share) into compute-bound training while filtering `41.3%` zero-variance groups and preserving `kl_k3 = 0.0` on all 10 steps.

## Direct Low-Rank FP8 Expert LoRA (`dA/dB`) and Adaptive GSPO

To train all 6,144 MoE experts (`expert_lora_rank=8`, `315M` parameters) inside the zero-copy `bitwise_fp8` path without a 61 GiB BF16 copy or 1.2 GB/layer dense `dW` tensors, `moe_experts_backward_grouped_lora` computes `dA = (dY B)^T X` and `dB = dY^T (X A^T)` directly via Hopper `torch._grouped_mm` while keeping immutable base FP8 snapshots in CPU RAM for live layer-by-layer FP8 sync (`3.7-4.0s`). On 1x H200 (`scripts/verify_direct_fp8_expert_lora.py`, `E=128, H=2048, I=768, r=8`), direct `dA/dB` matches dense `dW + bmm` within 1 BF16 ULP (`rel_max <= 0.0061`), runs 1.37x faster at `T=1024` (`2.12 ms` vs `2.91 ms`, 1.13x at `T=8192`), and saves `1,191 MB/layer` of backward HBM (`404 MB` vs `1,595 MB`).

Pairing direct FP8 expert LoRA with pre-step adaptive GSPO epoch early-stopping (`--adaptive-ppo-epochs`, rejecting an over-threshold update before `optimizer.step()` when `mean(|log s_i|) >= target_kl` or `clip_frac >= max_clip_frac`) produced the following 10-step 2048-token `s42` results (`kl_k3 = 0.0` and `45.8 GiB` peak HBM across all three `exp=8` runs):

| Run (`bitwise_fp8` + GSPO + DAPO, `exp=8`, 10 steps, `s42`) | LR / Max Ep | Mean Ep | Rollout tok/s | Wall Time | Fair BF16 MATH-500 (`n=150`) |
|---|---:|---:|---:|---:|---:|
| Fixed 4-epoch (`exp=8`) | `5e-5` / 4 | 4.0 | 2,759.8 | 15.4 min | 76.7% (115/150, 914 tok) |
| Pre-step adaptive (`target_kl=0.004`) | `5e-5` / 4 | 3.2 | 3,137.3 | 14.0 min (-9.1%) | 74.7% (112/150, 1,038 tok) |
| Post-step adaptive (`target_kl=0.015`, over-step) | `1e-4` / 8 | 4.0 | 2,386.3 | 15.3 min | 5.3% (8/150, collapsed) |

Unfreezing all 6,144 experts inside zero-copy `bitwise_fp8` lifted 10-step accuracy from 74.0% (`exp=0`, `43.2 GiB`) to 76.7% (`exp=8`, `45.8 GiB`) while cutting average eval length from 1,186 to 914 tokens. Pre-step adaptive early stopping at `lr=5e-5` saved 20% of optimizer epochs (`3.2/4`) and 9.1% E2E wall time (`74.7%`), whereas `lr=1e-4` on 315M expert LoRA params overshot the trust region in a single update (`|log s_i| = 0.0309`) and collapsed to 5.3%.

## Hard External Competition Eval (AIME24/25, AMC23, OlympiadBench)

To test whether 2048-token RL gains transfer beyond MATH-500 and survive 4x longer generation caps, `scripts/eval_moe_bf16.py` scored Base `Qwen3-30B-A3B` alongside `exp0_std_fp8_gspo`, `exp0_bitwise_fp8_gspo`, and `exp8_direct_fp8_gspo` (`s42`) in deterministic BF16 across `200` external competition problems (`30` AIME24, `30` AIME25, `40` AMC23, `100` single-answer OlympiadBench, `0/200` overlap with MATH-500 train) at `2048`, `4096`, and `8192` token caps with numeric/symbolic equivalence (`math_answers_equiv`):

| Benchmark (`max_tokens=8192`, BF16) | Base `Qwen3-30B-A3B` | `exp0_std_fp8_gspo` (90 GiB) | `exp0_bitwise_fp8_gspo` (29 GiB) | `exp8_direct_fp8_gspo` (46 GiB) |
|---|---:|---:|---:|---:|
| AIME 2024 (`n=30`) | 20.0% (6/30, 100% trunc) | 30.0% (9/30, +5/-2) | 30.0% (9/30, +5/-2, 13% trunc) | 30.0% (9/30, +4/-1) |
| AIME 2025 (`n=30`) | 10.0% (3/30, 100% trunc) | 20.0% (6/30, +5/-2) | 30.0% (9/30, +6/-0, 0% trunc) | 23.3% (7/30, +4/-0) |
| AMC 2023 (`n=40`) | 57.5% (23/40, 98% trunc) | 57.5% (23/40, +5/-5) | 65.0% (26/40, +8/-5, 0% trunc) | 72.5% (29/40, +9/-3, 2% trunc) |
| OlympiadBench (`n=100`) | 7.0% (7/100, 100% trunc) | 23.0% (23/100, +18/-2) | 19.0% (19/100, +13/-1, 9% trunc) | 21.0% (21/100, +17/-3) |
| Total (`n=200`, 0 overlap) | 19.5% (39/200, 8,153 tok) | 30.5% (61/200, 4,095 tok) | 31.5% (63/200, 2,265 tok) | 33.0% (66/200, 3,802 tok) |

Even with an `8,192`-token budget, Base `Qwen3-30B-A3B` still truncates `98-100%` of chains. The 2048-token RL checkpoints cut `8,192`-token truncation to `6.5%` (`exp0_bitwise_fp8_gspo`) and `21.5%` (`exp8_direct_fp8_gspo`), adding `+24` to `+27` net solved problems while using `2.1x` to `3.6x` fewer tokens. This evaluation uses single-seed (`s42`) checkpoints, so per-benchmark differences between trained models should be read as directional.

## Fast 6,144-Expert FP8 Sync, Single-Draw DAPO, and 80 GB H100 Proof

Two systems optimizations removed the remaining sync and DAPO top-up overheads on 6,144-expert `bitwise_fp8`:

- **FP8 sync**: `--gpu-base-fp8-experts` keeps immutable FP8 base snapshots on H200 GPU (`0.28s/sync`, 13.3x faster than `3.71s`), while the zero-extra-VRAM CPU path uses pinned host memory + double-buffered async CUDA stream H2D (`0.32s/sync`, 11.6x faster). Tracking `weights_dirty` skips redundant post-loop syncs when an adaptive epoch rejects pre-step.
- **Single-draw DAPO**: `--dapo-oversample-prompts 16 --dapo-max-resample-rounds 0` draws 64 sequences in one vLLM call, eliminating slow 2-4 prompt top-up retries and lifting rollout speed to `4,297.4 tok/s` (5.53x over BS=8).

| Hardware / Config (`bitwise_fp8` + GSPO, `exp=8`, 10 steps, `2048` tok) | Rollout tok/s | Sync s | Peak Memory (`alloc` / `dev`) | `kl_k3` / Flips | Wall Time |
|---|---:|---:|---|---|---:|
| H200 CPU-base + BS=48 DAPO + fixed 4 ep (`76.7%` MATH-500) | 2,759.8 | 3.71s | 45.8 GB / n/a | 0.0 / unmeasured | 15.4 min |
| H200 GPU-base + BS=64 single-draw DAPO + adaptive (`68.7%`, 27 upd) | 4,297.4 | 0.14s (0.28s full) | 74.7 GB / n/a | 0.0 / unmeasured | 11.5 min (-25.3%) |
| **H100 80GB pinned double-buf + BS=16 + fixed 4 ep + flip audit** | **1,291.5** | **0.32s** | **42.07 GiB / 78.42 GiB** | **0.0 / 0.0% (measured)** | **9.5 min** |

On the real `NVIDIA H100 80GB HBM3` (`79.19 GiB` total, `--max-model-len 8192 --gpu-mem-util 0.58 --pack-max-tokens 4096 --audit-expert-flips`), `Qwen3-30B-A3B` with all 6,144 experts unfrozen ran 10 live 4-epoch GSPO steps with zero OOMs, `64.45 GiB` peak reserved memory, `0.0` `kl_k3`, and `0.0%` measured 48-layer expert flips on every step.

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

Run GRPO, Dr. GRPO, or multi-epoch GSPO (`bitwise_fp8` + GSPO reaches 66.0% at 1024 tokens and 76.7% at 2048 tokens) and fair BF16 eval:

```bash
modal-pick run modal_app.py --train-grpo --grpo-mode bitwise_fp8 --loss-type gspo \
  --ppo-epochs 4 --lr 5e-5 --seed 42 --steps 40 --max-tokens 2048 --eval-samples 0
modal-pick run modal_app.py --train-grpo --grpo-mode bitwise_fp8 --loss-type gspo \
  --ppo-epochs 4 --lr 5e-5 --seed 42 --steps 10 --prompts-per-step 8 --group-size 4 \
  --expert-lora-rank 8 --gpu-base-fp8-experts --max-tokens 2048 --lm-head-chunk-size 1024 \
  --dapo-dynamic-sampling --dapo-oversample-prompts 16 --dapo-max-resample-rounds 0 \
  --adaptive-ppo-epochs --target-kl 0.004 --eval-samples 0
modal-pick run modal_app.py --gpu h100 --train-grpo --grpo-mode bitwise_fp8 --loss-type gspo \
  --ppo-epochs 4 --lr 5e-5 --seed 42 --steps 10 --prompts-per-step 4 --group-size 4 \
  --expert-lora-rank 8 --max-tokens 2048 --lm-head-chunk-size 1024 \
  --max-model-len 8192 --gpu-mem-util 0.58 --pack-max-tokens 4096 --audit-expert-flips --eval-samples 0
modal-pick run modal_app.py --eval-bf16 --eval-samples 150 --max-tokens 2048
modal-pick run modal_app.py --eval-bf16 --eval-datasets aime24,aime25,amc23,olympiadbench \
  --eval-max-tokens-list 2048,4096,8192 --eval-samples 100 --ckpt-dir /data/checkpoints_hard_eval
modal-pick run modal_app.py --profile-fp8-step
modal-pick run modal_app.py --verify-direct-fp8-lora
modal-pick run modal_app.py --bench-speedup
```

Regenerate charts from saved JSONs:

```bash
python3 scripts/plot_results.py
```

## Repo Layout

- `src/bitwise_flashrl_moe/bitwise_qwen3_moe.py`: Differentiable batch-invariant Qwen3-MoE LoRA trainer (BF16 and zero-copy FP8 STE, grouped-GEMM backward, direct low-rank FP8 expert LoRA `dA/dB`, Routing Replay)
- `src/bitwise_flashrl_moe/metrics.py`: Logprob mismatch (`kl_k1`, `kl_k3`, IS ratios) and top-k expert flip metrics
- `src/bitwise_flashrl_moe/grpo.py`: Verifiable math reward, GRPO and Dr. GRPO advantages, FlashRL TIS loss, token PPO loss, sequence-level GSPO loss, DAPO zero-variance group filtering, chunked `lm_head` log-probs, and adaptive PPO/GSPO early stopping
- `scripts/profile_bitwise_fp8_step.py`: H200 CUDA-event profiler for `bitwise_fp8` rollout, MoE FP8 dequant, `torch._grouped_mm` backward, and `lm_head` HBM
- `scripts/verify_direct_fp8_expert_lora.py`: H200 numerical, latency, and HBM check of direct low-rank `dA/dB` vs dense `dW + bmm`
- `scripts/check_moe_mismatch.py`: Phase 1 static mismatch, BS=1 vs BS=8 invariance, and 48-layer routing flip audit
- `scripts/verify_bitwise_moe.py`: Phase 2 BF16 `KL = 0.0`, `0.0%` flip, and backward gradient verifier
- `scripts/verify_bitwise_fp8_moe.py`: Phase 2 FP8 `KL = 0.0` and per-layer routing flip diagnostic
- `scripts/train_grpo_moe.py`: Single-H200 LoRA GRPO loop with zero-copy BF16/FP8, co-resident HBM, and live FP8 sync
- `scripts/eval_moe_bf16.py`: Single-load deterministic BF16 evaluator for MATH-500, GSM8K, AIME24/25, AMC23, and OlympiadBench across base + saved LoRA checkpoints with paired deltas, truncation stats, and train-overlap audit
- `scripts/bench_moe_speedup.py`: Grouped-GEMM backward + packed batching microbenchmark and 48-layer speedup check
- `scripts/verify_expert_lora.py`: Numerical check of grouped-GEMM `grad_w13`/`grad_w2` and vLLM FP8 expert layout inspector
- `scripts/plot_results.py`: Generates all 6 charts under `results/charts/`
- `modal_app.py`: Modal 1x H200 entrypoints for all phases
- `tests/`: Unit tests for metrics, GRPO/Dr. GRPO/TIS/GSPO loss, zero-copy pointer aliasing, and FP8 STE autograd
