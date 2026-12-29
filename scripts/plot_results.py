#!/usr/bin/env python3
"""Generate publication-ready charts from saved Qwen3-30B-A3B MoE audit and 3-seed GRPO JSONs."""

from __future__ import annotations

import json
from pathlib import Path
import statistics

import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
RESULTS = ROOT / "results"
CHARTS = RESULTS / "charts"


def plot_routing_flips_by_depth() -> Path:
    modes = [
        ("baseline", "Baseline BF16 (vLLM vs HF)", "#4C78A8", "o"),
        ("bitwise", "Bitwise BF16 (vLLM vs HF)", "#72B7B2", "s"),
        ("flashrl_fp8", "FlashRL FP8 (vLLM vs HF)", "#E45756", "^"),
        ("bitwise_fp8", "Bitwise FP8 (vLLM vs HF)", "#F58518", "D"),
    ]
    quartiles = ["layers_0_11", "layers_12_23", "layers_24_35", "layers_36_47"]
    labels = ["Layers 0-11", "Layers 12-23", "Layers 24-35", "Layers 36-47"]
    x = np.arange(len(quartiles))

    fig, ax = plt.subplots(figsize=(8.2, 4.4), dpi=180)
    for slug, label, color, marker in modes:
        data = json.loads((RESULTS / f"moe_audit_qwen3-30b-a3b_{slug}.json").read_text())
        by_depth = data["expert_flip_stats"]["by_depth_gen_tokens"]
        ys = [by_depth[q]["any_flip_frac"] * 100.0 for q in quartiles]
        ax.plot(x, ys, marker=marker, linewidth=2.2, markersize=7, color=color, label=label)
        for xi, yi in zip(x, ys):
            offset = 7 if slug in ("flashrl_fp8", "baseline") else -14
            ax.annotate(f"{yi:.1f}%", (xi, yi), textcoords="offset points", xytext=(0, offset), ha="center", fontsize=8, color=color)

    # BitwiseQwen3MoE trainer line (0.0% across all 4 depth quartiles)
    verify = json.loads((RESULTS / "verify_bitwise_qwen3-30b-a3b.json").read_text())
    v_depth = verify["expert_flip_stats"]["by_depth_gen_tokens"]
    v_ys = [v_depth[q]["any_flip_frac"] * 100.0 for q in quartiles]
    ax.plot(x, v_ys, marker="*", linewidth=2.5, markersize=9, color="#54A24B", label="BitwiseQwen3MoE (aligned, 0.0%)")

    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_ylabel("Top-8 Expert Routing Flip Rate (%)")
    ax.set_title("Qwen3-30B-A3B (48 Layers, 128 Experts): Routing Flips by Depth")
    ax.set_ylim(-5, 60)
    ax.grid(axis="y", linestyle="--", alpha=0.35)
    ax.legend(frameon=True, fontsize=8.0, loc="upper left", bbox_to_anchor=(0.0, 0.62))
    fig.tight_layout()

    out = CHARTS / "moe_routing_flips_by_depth.png"
    fig.savefig(out)
    plt.close(fig)
    return out


def plot_grpo_3seed_comparison() -> Path:
    ev = json.loads((RESULTS / "eval_bf16_math500_summary.json").read_text())
    modes = ["bitwise", "fp8_no_tis", "fp8_tis", "fp8_rr"]
    labels = ["Bitwise\nKL=0", "FP8\nno-TIS", "FP8\n+ TIS", "FP8 + RR\n+ TIS"]
    colors = ["#54A24B", "#E45756", "#F58518", "#4C78A8"]

    tps_means, kl_means, flip_means = [], [], []
    acc_means, acc_stds, acc_seeds = [], [], []
    for m in modes:
        rows = [json.loads((RESULTS / f"grpo_moe_qwen3-30b-a3b_{m}_s{s}_summary.json").read_text()) for s in (42, 43, 44)]
        tps_means.append(statistics.mean(r["mean_rollout_tok_per_sec"] for r in rows))
        kl_means.append(statistics.mean(r["mean_kl_k3"] for r in rows) * 1e3)  # in 1e-3 units
        flip_means.append(statistics.mean(r["mean_expert_flip_rate"] for r in rows) * 100.0)
        bm = ev["by_mode"][m]
        acc_means.append(bm["accuracy_mean"] * 100.0)
        acc_stds.append(bm["accuracy_std"] * 100.0)
        acc_seeds.append([r["accuracy"] * 100.0 for r in ev["runs"] if r["mode"] == m])

    base_acc = ev["base"]["accuracy"] * 100.0
    x = np.arange(len(modes))

    fig, axes = plt.subplots(1, 3, figsize=(13.2, 4.2), dpi=180)

    # Panel 1: Rollout throughput
    bars0 = axes[0].bar(x, tps_means, color=colors, width=0.58)
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(labels, fontsize=8.5)
    axes[0].set_ylabel("Rollout Throughput (tok/s)")
    axes[0].set_title("Rollout Speed (1x H200)")
    axes[0].set_ylim(0, 1420)
    axes[0].grid(axis="y", linestyle="--", alpha=0.35)
    for b, val in zip(bars0, tps_means):
        axes[0].text(b.get_x() + b.get_width() / 2, val + 25, f"{val:.0f}", ha="center", va="bottom", fontsize=8.5)

    # Panel 2: Train-inference KL (k3) and Expert Flip Rate
    w = 0.36
    b1 = axes[1].bar(x - w / 2, kl_means, width=w, color="#4C78A8", label="Mean KL k3 (x1e-3)")
    ax1_r = axes[1].twinx()
    b2 = ax1_r.bar(x + w / 2, flip_means, width=w, color="#E45756", alpha=0.85, label="Expert Flip Rate (%)")
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(labels, fontsize=8.5)
    axes[1].set_ylabel("Mean Train-Inf KL k3 (x1e-3)", color="#4C78A8")
    ax1_r.set_ylabel("Top-8 Expert Flip Rate (%)", color="#E45756")
    axes[1].set_title("Mismatch and Expert Flips")
    axes[1].set_ylim(0, 5.2)
    ax1_r.set_ylim(0, 52)
    axes[1].grid(axis="y", linestyle="--", alpha=0.35)
    for b, val in zip(b1, kl_means):
        axes[1].text(b.get_x() + b.get_width() / 2, val + 0.12, f"{val:.2f}", ha="center", va="bottom", fontsize=7.5, color="#4C78A8")
    for b, val in zip(b2, flip_means):
        ax1_r.text(b.get_x() + b.get_width() / 2, val + 1.0, f"{val:.1f}%", ha="center", va="bottom", fontsize=7.5, color="#E45756")
    lines1, labels1 = axes[1].get_legend_handles_labels()
    lines2, labels2 = ax1_r.get_legend_handles_labels()
    axes[1].legend(lines1 + lines2, labels1 + labels2, fontsize=7.5, loc="upper left")

    # Panel 3: Fair BF16 MATH-500 Accuracy (n=150, 3 seeds)
    axes[2].bar(x, acc_means, yerr=acc_stds, capsize=4, color=colors, alpha=0.82, width=0.58)
    for xi, seeds in zip(x, acc_seeds):
        axes[2].scatter([xi] * len(seeds), seeds, color="#1F1F1F", s=24, zorder=5)
    axes[2].axhline(base_acc, color="#333333", linestyle="--", linewidth=1.3, label=f"Base BF16 ({base_acc:.1f}%)")
    axes[2].set_xticks(x)
    axes[2].set_xticklabels(labels, fontsize=8.5)
    axes[2].set_ylabel("MATH-500 Accuracy (%)")
    axes[2].set_title("Fair BF16 Eval (n=150, 3 seeds)")
    axes[2].set_ylim(28, 56)
    axes[2].grid(axis="y", linestyle="--", alpha=0.35)
    axes[2].legend(fontsize=8, loc="lower right")
    for xi, mean_v, std_v in zip(x, acc_means, acc_stds):
        axes[2].text(xi, mean_v + std_v + 1.1, f"{mean_v:.1f}%", ha="center", va="bottom", fontsize=8.5)

    fig.suptitle("Qwen3-30B-A3B 40-Step LoRA GRPO on MATH-500 (3 Seeds, 1x H200)", fontsize=11.5, y=1.01)
    fig.tight_layout()

    out = CHARTS / "moe_grpo_3seed_comparison.png"
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    return out


def plot_speedup_and_exp_lora() -> Path:
    bench = json.loads((RESULTS / "bench_moe_speedup.json").read_text())["full_48l_step_bench"]
    ev = json.loads((RESULTS / "eval_bf16_math500_exp8_s100_summary.json").read_text())

    fig, axes = plt.subplots(1, 2, figsize=(11.4, 4.2), dpi=180)

    # Left panel: 48-layer fwd+bwd step time (8 x 1024 tokens)
    s_labels = ["Python Loop\nUnbatched", "grouped_mm\nUnbatched", "grouped_mm\n+ Packed"]
    s_vals = [
        bench["loop_unbatched_sec"],
        bench["grouped_unbatched_sec"],
        bench["grouped_packed_sec"],
    ]
    s_colors = ["#E45756", "#F58518", "#54A24B"]
    x0 = np.arange(len(s_labels))
    bars0 = axes[0].bar(x0, s_vals, color=s_colors, width=0.55)
    axes[0].set_xticks(x0)
    axes[0].set_xticklabels(s_labels, fontsize=8.5)
    axes[0].set_ylabel("48-Layer Fwd + Bwd Time (s)")
    axes[0].set_title("Qwen3-30B-A3B Train Step (8 x 1024 tok, 1x H200)")
    axes[0].set_ylim(0, 21.5)
    axes[0].grid(axis="y", linestyle="--", alpha=0.35)
    tags = ["1.0x", f"{bench['speedup_grouped_only']:.2f}x", f"{bench['speedup_grouped_packed']:.2f}x"]
    for b, val, tag in zip(bars0, s_vals, tags):
        axes[0].text(
            b.get_x() + b.get_width() / 2,
            val + 0.45,
            f"{val:.2f}s ({tag})",
            ha="center",
            va="bottom",
            fontsize=8.5,
        )

    # Right panel: 100-step Expert-LoRA (r=8) fair BF16 MATH-500 accuracy
    modes = ["bitwise", "fp8_tis", "fp8_no_tis", "fp8_rr"]
    m_labels = ["Bitwise\nKL=0", "FP8\n+ TIS", "FP8\nno-TIS", "FP8 + RR\n+ TIS"]
    m_colors = ["#54A24B", "#F58518", "#E45756", "#4C78A8"]
    accs = [ev["by_mode"][m]["accuracy_mean"] * 100.0 for m in modes]
    boxed = [ev["by_mode"][m]["boxed_frac_mean"] * 100.0 for m in modes]
    base_acc = ev["base"]["accuracy"] * 100.0

    x1 = np.arange(len(modes))
    w = 0.36
    b_acc = axes[1].bar(x1 - w / 2, accs, width=w, color=m_colors, label="BF16 Accuracy (%)")
    b_box = axes[1].bar(x1 + w / 2, boxed, width=w, color=m_colors, alpha=0.38, edgecolor=m_colors, linewidth=1.2, label="Boxed Frac (%)")
    axes[1].axhline(base_acc, color="#333333", linestyle="--", linewidth=1.3, label=f"Base BF16 ({base_acc:.1f}%)")
    axes[1].set_xticks(x1)
    axes[1].set_xticklabels(m_labels, fontsize=8.5)
    axes[1].set_ylabel("MATH-500 Score (%)")
    axes[1].set_title("100-Step Expert-LoRA r=8 (n=150, s42, BF16 Eval)")
    axes[1].set_ylim(25, 80)
    axes[1].grid(axis="y", linestyle="--", alpha=0.35)
    axes[1].legend(fontsize=8, loc="upper right")
    for b, val in zip(b_acc, accs):
        axes[1].text(b.get_x() + b.get_width() / 2, val + 0.9, f"{val:.1f}%", ha="center", va="bottom", fontsize=8)
    for b, val in zip(b_box, boxed):
        axes[1].text(b.get_x() + b.get_width() / 2, val + 0.9, f"{val:.1f}%", ha="center", va="bottom", fontsize=7.5, alpha=0.8)

    fig.tight_layout()
    out = CHARTS / "moe_speedup_and_exp_lora.png"
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    return out


def plot_zero_copy_and_bitwise_fp8() -> Path:
    bf16_sleep = json.loads((RESULTS / "grpo_moe_qwen3-30b-a3b_bitwise_s42_exp8_s100_summary.json").read_text())
    fp8_sleep = json.loads((RESULTS / "grpo_moe_qwen3-30b-a3b_fp8_rr_s42_exp8_s100_summary.json").read_text())
    bf16_zc = json.loads((RESULTS / "grpo_moe_qwen3-30b-a3b_bitwise_s42_zc10_summary.json").read_text())
    fp8_zc = json.loads((RESULTS / "grpo_moe_qwen3-30b-a3b_fp8_rr_s42_zc10_exp8_summary.json").read_text())
    bit_fp8 = json.loads((RESULTS / "grpo_moe_qwen3-30b-a3b_bitwise_fp8_s42_bitwise_fp8_s100_summary.json").read_text())

    ev_1024_exp8 = json.loads((RESULTS / "eval_bf16_math500_exp8_s100_summary.json").read_text())
    ev_1024_bfp8 = json.loads((RESULTS / "eval_bf16_math500_bitwise_fp8_s100_summary.json").read_text())
    ev_2048 = json.loads((RESULTS / "eval_bf16_math500_drgrpo_2048_summary.json").read_text())
    ev_2048_gspo = json.loads((RESULTS / "eval_bf16_math500_bitwise_fp8_gspo_2048_summary.json").read_text())

    fig, axes = plt.subplots(1, 2, figsize=(12.6, 4.4), dpi=180)

    # Left panel: End-to-end GRPO step time (max_tokens=1024, 1x H200)
    s_labels = [
        "BF16 Sleep\n(exp=8)",
        "FP8 RR Sleep\n(exp=8)",
        "BF16 Zero-Copy\n(KL=0)",
        "Bitwise FP8\n(KL=0, 29 GiB)",
        "FP8 RR Co-Res\n(exp=8)",
    ]
    s_vals = [
        bf16_sleep["total_sec"] / bf16_sleep["steps"],
        fp8_sleep["total_sec"] / fp8_sleep["steps"],
        bf16_zc["total_sec"] / bf16_zc["steps"],
        bit_fp8["total_sec"] / bit_fp8["steps"],
        fp8_zc["total_sec"] / fp8_zc["steps"],
    ]
    s_colors = ["#9E9E9E", "#B0BEC5", "#72B7B2", "#54A24B", "#4C78A8"]
    x0 = np.arange(len(s_labels))
    bars0 = axes[0].bar(x0, s_vals, color=s_colors, width=0.58)
    axes[0].set_xticks(x0)
    axes[0].set_xticklabels(s_labels, fontsize=8.0)
    axes[0].set_ylabel("End-to-End GRPO Step Time (s)")
    axes[0].set_title("Zero-Copy + Bitwise FP8 Step Time (1024 tok, 1x H200)")
    axes[0].set_ylim(0, 52)
    axes[0].grid(axis="y", linestyle="--", alpha=0.35)
    base_bf16 = s_vals[0]
    tags = [
        "1.0x",
        f"{base_bf16 / s_vals[1]:.2f}x",
        f"{base_bf16 / s_vals[2]:.2f}x",
        f"{base_bf16 / s_vals[3]:.2f}x",
        f"{s_vals[1] / s_vals[4]:.2f}x*",
    ]
    for b, val, tag in zip(bars0, s_vals, tags):
        axes[0].text(
            b.get_x() + b.get_width() / 2,
            val + 0.9,
            f"{val:.1f}s\n({tag})",
            ha="center",
            va="bottom",
            fontsize=7.8,
        )

    # Right panel: Fair BF16 MATH-500 accuracy (1024 vs 2048, n=150, s42)
    a_labels = [
        "Base\n1024",
        "Bitwise FP8\n1024 (100s)",
        "Bitwise BF16\n1024 (exp8)",
        "Base\n2048",
        "FP8 RR\n2048 DrGRPO",
        "Bitwise\n2048 DrGRPO",
        "Bitwise FP8\n2048 GSPO",
    ]
    a_vals = [
        ev_1024_bfp8["base"]["accuracy"] * 100.0,
        ev_1024_bfp8["by_mode"]["bitwise_fp8"]["accuracy_mean"] * 100.0,
        ev_1024_exp8["by_mode"]["bitwise"]["accuracy_mean"] * 100.0,
        ev_2048["base"]["accuracy"] * 100.0,
        ev_2048["by_mode"]["fp8_rr"]["accuracy_mean"] * 100.0,
        ev_2048["by_mode"]["bitwise"]["accuracy_mean"] * 100.0,
        ev_2048_gspo["by_mode"]["bitwise_fp8"]["accuracy_mean"] * 100.0,
    ]
    a_colors = ["#9E9E9E", "#54A24B", "#2E7D32", "#757575", "#4C78A8", "#72B7B2", "#1B5E20"]
    x1 = np.arange(len(a_labels))
    bars1 = axes[1].bar(x1, a_vals, color=a_colors, width=0.60)
    axes[1].axvline(2.5, color="#666666", linestyle=":", linewidth=1.2)
    axes[1].set_xticks(x1)
    axes[1].set_xticklabels(a_labels, fontsize=7.2)
    axes[1].set_ylabel("Fair BF16 MATH-500 Accuracy (%)")
    axes[1].set_title("Fair BF16 Eval: 1024 vs 2048 Tokens (n=150, s42)")
    axes[1].set_ylim(25, 84)
    axes[1].grid(axis="y", linestyle="--", alpha=0.35)
    for b, val in zip(bars1, a_vals):
        axes[1].text(
            b.get_x() + b.get_width() / 2,
            val + 0.8,
            f"{val:.1f}%",
            ha="center",
            va="bottom",
            fontsize=8.0,
        )

    fig.tight_layout()
    out = CHARTS / "moe_zero_copy_and_bitwise_fp8.png"
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    return out


def plot_offpolicy_gspo_stress() -> Path:
    ev_off = json.loads((RESULTS / "eval_bf16_math500_offpolicy_e4_summary.json").read_text())
    ev_bg = json.loads((RESULTS / "eval_bf16_math500_bitwise_fp8_gspo_e4_summary.json").read_text())

    train_files = [
        ("fp8_tis", "FP8 + TIS\n(exp=8)", "grpo_moe_qwen3-30b-a3b_fp8_tis_s42_offpolicy_e4_exp8_summary.json", "#E45756"),
        ("fp8_rr", "FP8 + RR\n(exp=8)", "grpo_moe_qwen3-30b-a3b_fp8_rr_s42_offpolicy_e4_exp8_summary.json", "#B279A2"),
        ("bitwise_fp8", "Bitwise FP8\n+ GRPO", "grpo_moe_qwen3-30b-a3b_bitwise_fp8_s42_offpolicy_e4_summary.json", "#9E9E9E"),
        ("fp8_gspo", "FP8 + GSPO\n(exp=8)", "grpo_moe_qwen3-30b-a3b_fp8_gspo_s42_offpolicy_e4_exp8_summary.json", "#4C78A8"),
        ("fp8_no_tis", "FP8 no-TIS\n(exp=8)", "grpo_moe_qwen3-30b-a3b_fp8_no_tis_s42_offpolicy_e4_exp8_summary.json", "#F58518"),
        ("bitwise_fp8_gspo", "Bitwise FP8\n+ GSPO", "grpo_moe_qwen3-30b-a3b_bitwise_fp8_s42_bitwise_fp8_gspo_e4_summary.json", "#54A24B"),
    ]

    accs, boxed, kls, avg_toks, labels, colors = [], [], [], [], [], []
    base_acc = ev_off["base"]["accuracy"] * 100.0
    base_toks = ev_off["base"]["total_tokens"] / ev_off["base"]["num_samples"]

    for key, label, fname, color in train_files:
        tr = json.loads((RESULTS / fname).read_text())
        kls.append(tr["mean_kl_k3"] * 1e3)
        if key == "bitwise_fp8_gspo":
            run = ev_bg["runs"][0]
        else:
            run = next(r for r in ev_off["runs"] if r["mode"] == key)
        accs.append(run["accuracy"] * 100.0)
        boxed.append(run["boxed_frac"] * 100.0)
        avg_toks.append(run["total_tokens"] / run["num_samples"])
        labels.append(label)
        colors.append(color)

    fig, axes = plt.subplots(1, 2, figsize=(12.8, 4.4), dpi=180)
    x = np.arange(len(labels))
    w = 0.38

    # Left panel: Fair BF16 MATH-500 accuracy & boxed_frac under 4 PPO epochs (lr=8e-5)
    b_acc = axes[0].bar(x - w / 2, accs, width=w, color=colors, label="BF16 Accuracy (%)")
    b_box = axes[0].bar(x + w / 2, boxed, width=w, color=colors, alpha=0.35, edgecolor=colors, linewidth=1.2, label="Boxed Frac (%)")
    axes[0].axhline(base_acc, color="#333333", linestyle="--", linewidth=1.3, label=f"Base BF16 ({base_acc:.1f}%)")
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(labels, fontsize=7.8)
    axes[0].set_ylabel("MATH-500 Score (%)")
    axes[0].set_title("Off-Policy Stress Test: 4 PPO Epochs, lr=8e-5 (n=150, s42)")
    axes[0].set_ylim(0, 112)
    axes[0].grid(axis="y", linestyle="--", alpha=0.35)
    axes[0].legend(fontsize=7.8, loc="upper left")
    for b, val in zip(b_acc, accs):
        axes[0].text(b.get_x() + b.get_width() / 2, val + 1.5, f"{val:.1f}%", ha="center", va="bottom", fontsize=7.5)
    for b, val in zip(b_box, boxed):
        axes[0].text(b.get_x() + b.get_width() / 2, val + 1.5, f"{val:.0f}%", ha="center", va="bottom", fontsize=7.0, alpha=0.8)

    # Right panel: Mean Train-Inf KL (x1e-3) & Avg Eval Length
    b_kl = axes[1].bar(x - w / 2, kls, width=w, color="#4C78A8", label="Mean KL k3 (x1e-3)")
    ax1_r = axes[1].twinx()
    b_tok = ax1_r.bar(x + w / 2, avg_toks, width=w, color="#72B7B2", alpha=0.82, label="Avg Eval Tokens")
    ax1_r.axhline(base_toks, color="#333333", linestyle=":", linewidth=1.2, label=f"Base Length ({base_toks:.0f} tok)")
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(labels, fontsize=7.8)
    axes[1].set_ylabel("Mean Train-Inf KL k3 (x1e-3)", color="#4C78A8")
    ax1_r.set_ylabel("Avg Eval Tokens / Problem", color="#2B6F6B")
    axes[1].set_title("KL Divergence & Reasoning Conciseness (4 PPO Epochs)")
    axes[1].set_ylim(0, 310)
    ax1_r.set_ylim(0, 1220)
    axes[1].grid(axis="y", linestyle="--", alpha=0.35)
    for b, val in zip(b_kl, kls):
        axes[1].text(b.get_x() + b.get_width() / 2, val + 5.0, f"{val:.1f}" if val > 0 else "0.0", ha="center", va="bottom", fontsize=7.2, color="#4C78A8")
    for b, val in zip(b_tok, avg_toks):
        ax1_r.text(b.get_x() + b.get_width() / 2, val + 18, f"{val:.0f}", ha="center", va="bottom", fontsize=7.2, color="#2B6F6B")
    l1, lb1 = axes[1].get_legend_handles_labels()
    l2, lb2 = ax1_r.get_legend_handles_labels()
    axes[1].legend(l1 + l2, lb1 + lb2, fontsize=7.3, loc="upper right")

    fig.tight_layout()
    out = CHARTS / "moe_offpolicy_gspo_stress.png"
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    return out


def plot_2x2_ablation_2048() -> Path:
    ev_2x2 = json.loads((RESULTS / "eval_bf16_math500_2x2_2048_summary.json").read_text())
    ev_m3 = json.loads((RESULTS / "eval_bf16_math500_bitwise_fp8_gspo_2048_3seed_summary.json").read_text())
    ev_g3 = json.loads((RESULTS / "eval_bf16_gsm8k_bitwise_fp8_gspo_2048_3seed_summary.json").read_text())

    fig, axes = plt.subplots(1, 2, figsize=(12.6, 4.4), dpi=180)

    # Left panel: Matched 2x2 at 2048 tokens (exp=0, lr=5e-5, 4 PPO epochs, s42)
    c_labels = [
        "Std FP8\n+ Token PPO",
        "Bitwise FP8\n+ Token PPO",
        "Std FP8\n+ GSPO",
        "Bitwise FP8\n+ GSPO",
    ]
    c_accs = [
        ev_2x2["by_mode"]["fp8_tis"]["accuracy_mean"] * 100.0,
        ev_2x2["by_mode"]["bitwise_fp8"]["accuracy_mean"] * 100.0,
        ev_2x2["by_mode"]["fp8_gspo"]["accuracy_mean"] * 100.0,
        ev_m3["runs"][0]["accuracy"] * 100.0,
    ]
    c_toks = [
        next(r for r in ev_2x2["runs"] if r["mode"] == "fp8_tis")["total_tokens"] / 150.0,
        next(r for r in ev_2x2["runs"] if r["mode"] == "bitwise_fp8")["total_tokens"] / 150.0,
        next(r for r in ev_2x2["runs"] if r["mode"] == "fp8_gspo")["total_tokens"] / 150.0,
        ev_m3["runs"][0]["total_tokens"] / 150.0,
    ]
    c_colors = ["#E45756", "#F58518", "#4C78A8", "#54A24B"]
    base_2048 = ev_2x2["base"]["accuracy"] * 100.0
    x0 = np.arange(len(c_labels))
    bars0 = axes[0].bar(x0, c_accs, color=c_colors, width=0.56)
    axes[0].axhline(base_2048, color="#333333", linestyle="--", linewidth=1.3, label=f"Base 2048 ({base_2048:.1f}%)")
    axes[0].set_xticks(x0)
    axes[0].set_xticklabels(c_labels, fontsize=8.3)
    axes[0].set_ylabel("Fair BF16 MATH-500 Accuracy (%)")
    axes[0].set_title("Matched 2x2 Ablation (2048 tok, exp=0, lr=5e-5, s42)")
    axes[0].set_ylim(25, 88)
    axes[0].grid(axis="y", linestyle="--", alpha=0.35)
    axes[0].legend(fontsize=8.0, loc="upper left")
    for b, val, tok in zip(bars0, c_accs, c_toks):
        axes[0].text(
            b.get_x() + b.get_width() / 2,
            val + 1.2,
            f"{val:.1f}%\n({tok:.0f} tok)",
            ha="center",
            va="bottom",
            fontsize=7.8,
        )

    # Right panel: 3-seed MATH-500 (2048) & External GSM8K (1024, zero GSM8K training)
    b_labels = ["MATH-500\nBase", "MATH-500\nBitwise+GSPO\n(3 seeds)", "GSM8K (ext)\nBase", "GSM8K (ext)\nBitwise+GSPO\n(3 seeds)"]
    m_mean = ev_m3["by_mode"]["bitwise_fp8"]["accuracy_mean"] * 100.0
    m_std = ev_m3["by_mode"]["bitwise_fp8"]["accuracy_std"] * 100.0
    m_seeds = [r["accuracy"] * 100.0 for r in ev_m3["runs"]]
    g_mean = ev_g3["by_mode"]["bitwise_fp8"]["accuracy_mean"] * 100.0
    g_std = ev_g3["by_mode"]["bitwise_fp8"]["accuracy_std"] * 100.0
    g_seeds = [r["accuracy"] * 100.0 for r in ev_g3["runs"]]

    b_vals = [ev_m3["base"]["accuracy"] * 100.0, m_mean, ev_g3["base"]["accuracy"] * 100.0, g_mean]
    b_errs = [0.0, m_std, 0.0, g_std]
    b_colors = ["#9E9E9E", "#54A24B", "#9E9E9E", "#2E7D32"]
    x1 = np.arange(len(b_labels))
    bars1 = axes[1].bar(x1, b_vals, yerr=b_errs, capsize=4, color=b_colors, width=0.55)
    axes[1].scatter([1] * len(m_seeds), m_seeds, color="#1F1F1F", s=26, zorder=5)
    axes[1].scatter([3] * len(g_seeds), g_seeds, color="#1F1F1F", s=26, zorder=5)
    axes[1].set_xticks(x1)
    axes[1].set_xticklabels(b_labels, fontsize=8.0)
    axes[1].set_ylabel("Fair BF16 Accuracy (%, n=150)")
    axes[1].set_title("3-Seed Replication & External GSM8K Transfer (29 GiB)")
    axes[1].set_ylim(25, 105)
    axes[1].grid(axis="y", linestyle="--", alpha=0.35)
    for xi, val, err in zip(x1, b_vals, b_errs):
        lbl = f"{val:.1f}%\n(+/-{err:.1f})" if err > 0 else f"{val:.1f}%"
        axes[1].text(xi, val + err + 1.5, lbl, ha="center", va="bottom", fontsize=8.0)

    fig.tight_layout()
    out = CHARTS / "moe_2x2_ablation_2048.png"
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    return out


def main() -> None:
    CHARTS.mkdir(parents=True, exist_ok=True)
    p1 = plot_routing_flips_by_depth()
    p2 = plot_grpo_3seed_comparison()
    p3 = plot_speedup_and_exp_lora()
    p4 = plot_zero_copy_and_bitwise_fp8()
    p5 = plot_offpolicy_gspo_stress()
    p6 = plot_2x2_ablation_2048()
    print(f"Saved {p1}")
    print(f"Saved {p2}")
    print(f"Saved {p3}")
    print(f"Saved {p4}")
    print(f"Saved {p5}")
    print(f"Saved {p6}")


if __name__ == "__main__":
    main()
