"""Modal 1x H200 runner for Qwen3-30B-A3B MoE mismatch and expert-flip audit.

Pinned to `cursorhackathon` via `.modal-profile`.
Run with:
  modal-pick run modal_app.py --mode baseline
  modal-pick run modal_app.py --mode bitwise
  modal-pick run modal_app.py --mode flashrl_fp8
"""

from __future__ import annotations

import json
import os
from pathlib import Path
import subprocess

import modal

ROOT = Path(__file__).resolve().parent
DATA_VOL = modal.Volume.from_name("bitwise-flashrl-moe", create_if_missing=True)

image = (
    modal.Image.debian_slim(python_version="3.12")
    .apt_install("git")
    .pip_install(
        "vllm>=0.8.5",
        "transformers>=4.51.0",
        "peft>=0.15.0",
        "accelerate>=1.6.0",
        "huggingface-hub>=0.30.0",
        "datasets>=3.0.0",
        "sympy",
    )
    .env({"HF_HOME": "/data/hf_cache", "PYTHONPATH": "/app/src"})
    .add_local_dir(ROOT / "src", "/app/src")
    .add_local_file(ROOT / "scripts/check_moe_mismatch.py", "/app/scripts/check_moe_mismatch.py")
    .add_local_file(ROOT / "scripts/verify_bitwise_moe.py", "/app/scripts/verify_bitwise_moe.py")
    .add_local_file(ROOT / "scripts/train_grpo_moe.py", "/app/scripts/train_grpo_moe.py")
    .add_local_file(ROOT / "scripts/eval_moe_bf16.py", "/app/scripts/eval_moe_bf16.py")
    .add_local_file(ROOT / "scripts/bench_moe_speedup.py", "/app/scripts/bench_moe_speedup.py")
    .add_local_file(ROOT / "scripts/verify_expert_lora.py", "/app/scripts/verify_expert_lora.py")
    .add_local_file(ROOT / "scripts/verify_bitwise_fp8_moe.py", "/app/scripts/verify_bitwise_fp8_moe.py")
    .add_local_file(ROOT / "scripts/profile_bitwise_fp8_step.py", "/app/scripts/profile_bitwise_fp8_step.py")
    .add_local_file(
        ROOT / "scripts/verify_direct_fp8_expert_lora.py",
        "/app/scripts/verify_direct_fp8_expert_lora.py",
    )
    .add_local_file(ROOT / "prompts_math.json", "/app/prompts_math.json")
)

app = modal.App("bitwise-flashrl-moe")


@app.function(
    image=image,
    gpu="H200",
    volumes={"/data": DATA_VOL},
    timeout=1800,
    retries=0,
)
def run_moe_audit(
    model: str = "Qwen/Qwen3-30B-A3B",
    mode: str = "baseline",
    max_tokens: int = 256,
) -> dict:
    slug = model.rstrip("/").split("/")[-1].lower()
    out_path = Path("/data/results") / f"moe_audit_{slug}_{mode}.json"
    env = dict(os.environ)
    env["PYTHONPATH"] = "/app/src"
    subprocess.run(
        [
            "python",
            "/app/scripts/check_moe_mismatch.py",
            "--model",
            model,
            "--mode",
            mode,
            "--prompts",
            "/app/prompts_math.json",
            "--max-tokens",
            str(max_tokens),
            "--out",
            str(out_path),
        ],
        check=True,
        env=env,
    )
    DATA_VOL.commit()
    return json.loads(out_path.read_text())


@app.function(image=image, timeout=120)
def inspect_moe_sources() -> str:
    import inspect
    import vllm.config.vllm as vcfg
    import vllm.model_executor.layers.quantization.fp8 as fp8_mod

    vcfg_lines = inspect.getsource(vcfg).splitlines()
    bi_hits = [
        f"{i+1}: {l}"
        for i, l in enumerate(vcfg_lines)
        if "BATCH_INVARIANT" in l or "batch_invariant" in l
    ]
    cls_names = [n for n in dir(fp8_mod) if "Online" in n or "Fp8" in n]
    online_src = ""
    for n in cls_names:
        obj = getattr(fp8_mod, n)
        if isinstance(obj, type) and hasattr(obj, "apply") and "Online" in n:
            online_src += f"\n=== {n}.apply ===\n" + inspect.getsource(obj.apply)[:2000]
    return "\n".join([
        "=== vllm.config.vllm batch_invariant lines ===",
        *bi_hits[:30],
        "=== fp8_mod classes ===",
        str(cls_names),
        online_src,
    ])


@app.function(
    image=image,
    gpu="H200",
    volumes={"/data": DATA_VOL},
    timeout=1800,
    retries=0,
)
def run_verify_bitwise(
    model: str = "Qwen/Qwen3-30B-A3B",
    max_tokens: int = 256,
) -> dict:
    slug = model.rstrip("/").split("/")[-1].lower()
    out_path = Path("/data/results") / f"verify_bitwise_{slug}.json"
    env = dict(os.environ)
    env["PYTHONPATH"] = "/app/src"
    subprocess.run(
        [
            "python",
            "/app/scripts/verify_bitwise_moe.py",
            "--model",
            model,
            "--prompts",
            "/app/prompts_math.json",
            "--max-tokens",
            str(max_tokens),
            "--out",
            str(out_path),
        ],
        check=True,
        env=env,
    )
    DATA_VOL.commit()
    return json.loads(out_path.read_text())


def _run_grpo_moe_impl(
    model: str = "Qwen/Qwen3-30B-A3B",
    mode: str = "bitwise",
    steps: int = 3,
    max_tokens: int = 256,
    eval_samples: int = 0,
    group_size: int = 4,
    prompts_per_step: int = 2,
    tis_clip: float = 2.0,
    loss_type: str = "grpo",
    ppo_epochs: int = 1,
    gspo_clip_eps: float = 0.1,
    adaptive_ppo_epochs: bool = False,
    max_clip_frac: float = 0.25,
    target_kl: float = 0.02,
    lr: float = 2e-5,
    seed: int = 42,
    lora_rank: int = 32,
    router_lora_rank: int = 8,
    expert_lora_rank: int = 0,
    gpu_base_fp8_experts: bool = False,
    lm_head_chunk_size: int = 1024,
    dapo_dynamic_sampling: bool = False,
    dapo_oversample_factor: float = 1.5,
    dapo_oversample_prompts: int = 0,
    dapo_max_resample_rounds: int = 1,
    prompts_file: str = "",
    ckpt_dir: str = "/data/checkpoints",
    gpu_mem_util: float = 0.85,
    max_model_len: int = 0,
    pack_max_tokens: int = 8192,
    audit_expert_flips: bool = False,
) -> dict:
    slug = model.rstrip("/").split("/")[-1].lower()
    out_dir = Path("/data/results")
    cmd = [
        "python",
        "/app/scripts/train_grpo_moe.py",
        "--model",
        model,
        "--mode",
        mode,
        "--steps",
        str(steps),
        "--max-tokens",
        str(max_tokens),
        "--eval-samples",
        str(eval_samples),
        "--group-size",
        str(group_size),
        "--prompts-per-step",
        str(prompts_per_step),
        "--tis-clip",
        str(tis_clip),
        "--loss-type",
        loss_type,
        "--ppo-epochs",
        str(ppo_epochs),
        "--gspo-clip-eps",
        str(gspo_clip_eps),
        "--max-clip-frac",
        str(max_clip_frac),
        "--target-kl",
        str(target_kl),
        "--lr",
        str(lr),
        "--seed",
        str(seed),
        "--lora-rank",
        str(lora_rank),
        "--router-lora-rank",
        str(router_lora_rank),
        "--expert-lora-rank",
        str(expert_lora_rank),
        "--lm-head-chunk-size",
        str(lm_head_chunk_size),
        "--dapo-oversample-factor",
        str(dapo_oversample_factor),
        "--dapo-oversample-prompts",
        str(dapo_oversample_prompts),
        "--dapo-max-resample-rounds",
        str(dapo_max_resample_rounds),
        "--gpu-mem-util",
        str(gpu_mem_util),
        "--pack-max-tokens",
        str(pack_max_tokens),
        "--out-dir",
        str(out_dir),
        "--save-lora-path",
        f"{ckpt_dir}/{slug}_{mode}_s{seed}.pt",
    ]
    if max_model_len > 0:
        cmd.extend(["--max-model-len", str(max_model_len)])
    if audit_expert_flips:
        cmd.append("--audit-expert-flips")
    if gpu_base_fp8_experts:
        cmd.append("--gpu-base-fp8-experts")
    if dapo_dynamic_sampling:
        cmd.append("--dapo-dynamic-sampling")
    if adaptive_ppo_epochs:
        cmd.append("--adaptive-ppo-epochs")
    if prompts_file:
        cmd.extend(["--prompts", prompts_file])

    env = dict(os.environ)
    env["PYTHONPATH"] = "/app/src"
    Path(ckpt_dir).mkdir(parents=True, exist_ok=True)
    subprocess.run(cmd, check=True, env=env)
    DATA_VOL.commit()
    summary_path = out_dir / f"grpo_moe_{slug}_{mode}_s{seed}_summary.json"
    return json.loads(summary_path.read_text())


@app.function(
    image=image,
    gpu="H200",
    memory=196608,
    volumes={"/data": DATA_VOL},
    timeout=7200,
    retries=0,
)
def run_grpo_moe(
    model: str = "Qwen/Qwen3-30B-A3B",
    mode: str = "bitwise",
    steps: int = 3,
    max_tokens: int = 256,
    eval_samples: int = 0,
    group_size: int = 4,
    prompts_per_step: int = 2,
    tis_clip: float = 2.0,
    loss_type: str = "grpo",
    ppo_epochs: int = 1,
    gspo_clip_eps: float = 0.1,
    adaptive_ppo_epochs: bool = False,
    max_clip_frac: float = 0.25,
    target_kl: float = 0.02,
    lr: float = 2e-5,
    seed: int = 42,
    lora_rank: int = 32,
    router_lora_rank: int = 8,
    expert_lora_rank: int = 0,
    gpu_base_fp8_experts: bool = False,
    lm_head_chunk_size: int = 1024,
    dapo_dynamic_sampling: bool = False,
    dapo_oversample_factor: float = 1.5,
    dapo_oversample_prompts: int = 0,
    dapo_max_resample_rounds: int = 1,
    prompts_file: str = "",
    ckpt_dir: str = "/data/checkpoints",
    gpu_mem_util: float = 0.85,
    max_model_len: int = 0,
    pack_max_tokens: int = 8192,
    audit_expert_flips: bool = False,
) -> dict:
    return _run_grpo_moe_impl(**locals())


@app.function(
    image=image,
    gpu="H100",
    memory=196608,
    volumes={"/data": DATA_VOL},
    timeout=3600,
    retries=0,
)
def run_grpo_moe_h100(
    model: str = "Qwen/Qwen3-30B-A3B",
    mode: str = "bitwise",
    steps: int = 3,
    max_tokens: int = 256,
    eval_samples: int = 0,
    group_size: int = 4,
    prompts_per_step: int = 2,
    tis_clip: float = 2.0,
    loss_type: str = "grpo",
    ppo_epochs: int = 1,
    gspo_clip_eps: float = 0.1,
    adaptive_ppo_epochs: bool = False,
    max_clip_frac: float = 0.25,
    target_kl: float = 0.02,
    lr: float = 2e-5,
    seed: int = 42,
    lora_rank: int = 32,
    router_lora_rank: int = 8,
    expert_lora_rank: int = 0,
    gpu_base_fp8_experts: bool = False,
    lm_head_chunk_size: int = 1024,
    dapo_dynamic_sampling: bool = False,
    dapo_oversample_factor: float = 1.5,
    dapo_oversample_prompts: int = 0,
    dapo_max_resample_rounds: int = 1,
    prompts_file: str = "",
    ckpt_dir: str = "/data/checkpoints",
    gpu_mem_util: float = 0.85,
    max_model_len: int = 0,
    pack_max_tokens: int = 8192,
    audit_expert_flips: bool = False,
) -> dict:
    return _run_grpo_moe_impl(**locals())


@app.function(
    image=image,
    gpu="H200",
    memory=196608,
    volumes={"/data": DATA_VOL},
    timeout=5400,
    retries=0,
)
def run_eval_moe_bf16(
    model: str = "Qwen/Qwen3-30B-A3B",
    eval_samples: int = 150,
    max_tokens: int = 1024,
    checkpoint_dir: str = "/data/checkpoints",
    dataset: str = "math500",
    eval_datasets: str = "",
    eval_max_tokens_list: str = "",
) -> dict:
    tag = eval_datasets.replace(",", "_") if eval_datasets else dataset
    out_path = Path("/data/results") / f"eval_bf16_{tag}_summary.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    env = dict(os.environ)
    env["PYTHONPATH"] = "/app/src"
    cmd = [
        "python",
        "/app/scripts/eval_moe_bf16.py",
        "--model",
        model,
        "--dataset",
        dataset,
        "--checkpoint-dir",
        checkpoint_dir,
        "--eval-samples",
        str(eval_samples),
        "--max-tokens",
        str(max_tokens),
        "--out",
        str(out_path),
    ]
    if eval_datasets:
        cmd.extend(["--datasets", eval_datasets])
    if eval_max_tokens_list:
        cmd.extend(["--max-tokens-list", eval_max_tokens_list])
    subprocess.run(cmd, check=True, env=env)
    DATA_VOL.commit()
    return json.loads(out_path.read_text())


@app.function(
    image=image,
    gpu="H200",
    memory=131072,
    volumes={"/data": DATA_VOL},
    timeout=1800,
    retries=0,
)
def run_bench_speedup(model: str = "Qwen/Qwen3-30B-A3B") -> dict:
    out_path = Path("/data/results") / "bench_moe_speedup.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    env = dict(os.environ)
    env["PYTHONPATH"] = "/app/src"
    subprocess.run(
        [
            "python",
            "/app/scripts/bench_moe_speedup.py",
            "--model",
            model,
            "--prompts",
            "/app/prompts_math.json",
            "--out",
            str(out_path),
        ],
        check=True,
        env=env,
    )
    DATA_VOL.commit()
    return json.loads(out_path.read_text())


@app.function(
    image=image,
    gpu="H200",
    volumes={"/data": DATA_VOL},
    timeout=900,
    retries=0,
)
def run_verify_expert_lora() -> None:
    env = dict(os.environ)
    env["PYTHONPATH"] = "/app/src"
    subprocess.run(["python", "/app/scripts/verify_expert_lora.py"], check=True, env=env)


@app.function(
    image=image,
    gpu="H200",
    volumes={"/data": DATA_VOL},
    timeout=900,
    retries=0,
)
def run_verify_bitwise_fp8() -> None:
    env = dict(os.environ)
    env["PYTHONPATH"] = "/app/src"
    subprocess.run(["python", "/app/scripts/verify_bitwise_fp8_moe.py"], check=True, env=env)


@app.function(
    image=image,
    gpu="H200",
    volumes={"/data": DATA_VOL},
    timeout=900,
    retries=0,
)
def run_profile_fp8_step() -> dict:
    env = dict(os.environ)
    env["PYTHONPATH"] = "/app/src"
    subprocess.run(["python", "/app/scripts/profile_bitwise_fp8_step.py"], check=True, env=env)
    DATA_VOL.commit()
    return json.loads(Path("/data/results/profile_bitwise_fp8_step.json").read_text())


@app.function(
    image=image,
    gpu="H200",
    volumes={"/data": DATA_VOL},
    timeout=900,
    retries=0,
)
def run_verify_direct_fp8_lora() -> dict:
    env = dict(os.environ)
    env["PYTHONPATH"] = "/app/src"
    subprocess.run(["python", "/app/scripts/verify_direct_fp8_expert_lora.py"], check=True, env=env)
    DATA_VOL.commit()
    return json.loads(Path("/data/results/verify_direct_fp8_expert_lora.json").read_text())


@app.local_entrypoint()
def main(
    model: str = "Qwen/Qwen3-30B-A3B",
    mode: str = "baseline",
    max_tokens: int = 256,
    inspect_sources: bool = False,
    verify_bitwise: bool = False,
    train_grpo: bool = False,
    grpo_mode: str = "bitwise",
    steps: int = 3,
    eval_samples: int = 0,
    group_size: int = 4,
    prompts_per_step: int = 2,
    tis_clip: float = 2.0,
    loss_type: str = "grpo",
    ppo_epochs: int = 1,
    gspo_clip_eps: float = 0.1,
    adaptive_ppo_epochs: bool = False,
    max_clip_frac: float = 0.25,
    target_kl: float = 0.02,
    lr: float = 2e-5,
    seed: int = 42,
    lora_rank: int = 32,
    router_lora_rank: int = 8,
    expert_lora_rank: int = 0,
    gpu_base_fp8_experts: bool = False,
    lm_head_chunk_size: int = 1024,
    dapo_dynamic_sampling: bool = False,
    dapo_oversample_factor: float = 1.5,
    dapo_oversample_prompts: int = 0,
    dapo_max_resample_rounds: int = 1,
    prompts_file: str = "",
    ckpt_dir: str = "/data/checkpoints",
    eval_bf16: bool = False,
    eval_dataset: str = "math500",
    eval_datasets: str = "",
    eval_max_tokens_list: str = "",
    bench_speedup: bool = False,
    verify_expert_lora: bool = False,
    verify_bitwise_fp8: bool = False,
    profile_fp8_step: bool = False,
    verify_direct_fp8_lora: bool = False,
    out_tag: str = "",
    gpu: str = "h200",
    gpu_mem_util: float = 0.85,
    max_model_len: int = 0,
    pack_max_tokens: int = 8192,
    audit_expert_flips: bool = False,
) -> None:
    if inspect_sources:
        print(inspect_moe_sources.remote())
        return
    if verify_expert_lora:
        run_verify_expert_lora.remote()
        return
    if verify_bitwise_fp8:
        run_verify_bitwise_fp8.remote()
        return
    if profile_fp8_step:
        report = run_profile_fp8_step.remote()
        local_out = ROOT / "results" / "profile_bitwise_fp8_step.json"
        local_out.parent.mkdir(parents=True, exist_ok=True)
        local_out.write_text(json.dumps(report, indent=2) + "\n")
        print(f"Saved report to {local_out}")
        return
    if verify_direct_fp8_lora:
        report = run_verify_direct_fp8_lora.remote()
        local_out = ROOT / "results" / "verify_direct_fp8_expert_lora.json"
        local_out.parent.mkdir(parents=True, exist_ok=True)
        local_out.write_text(json.dumps(report, indent=2) + "\n")
        print(f"Saved report to {local_out}")
        return
    if bench_speedup:
        report = run_bench_speedup.remote(model=model)
        local_out = ROOT / "results" / "bench_moe_speedup.json"
        local_out.parent.mkdir(parents=True, exist_ok=True)
        local_out.write_text(json.dumps(report, indent=2) + "\n")
        print(f"Saved report to {local_out}")
        print(json.dumps(report, indent=2))
        return
    if verify_bitwise:
        report = run_verify_bitwise.remote(model=model, max_tokens=max_tokens)
        slug = model.rstrip("/").split("/")[-1].lower()
        local_out = ROOT / "results" / f"verify_bitwise_{slug}.json"
        local_out.parent.mkdir(parents=True, exist_ok=True)
        local_out.write_text(json.dumps(report, indent=2) + "\n")
        print(f"Saved report to {local_out}")
        print(json.dumps(report, indent=2))
        return
    if train_grpo:
        remote_prompts = prompts_file
        if prompts_file and Path(prompts_file).name == "prompts_math.json":
            remote_prompts = "/app/prompts_math.json"
        run_remote = run_grpo_moe_h100.remote if gpu.lower() == "h100" else run_grpo_moe.remote
        report = run_remote(
            model=model,
            mode=grpo_mode,
            steps=steps,
            max_tokens=max_tokens,
            eval_samples=eval_samples,
            group_size=group_size,
            prompts_per_step=prompts_per_step,
            tis_clip=tis_clip,
            loss_type=loss_type,
            ppo_epochs=ppo_epochs,
            gspo_clip_eps=gspo_clip_eps,
            adaptive_ppo_epochs=adaptive_ppo_epochs,
            max_clip_frac=max_clip_frac,
            target_kl=target_kl,
            lr=lr,
            seed=seed,
            lora_rank=lora_rank,
            router_lora_rank=router_lora_rank,
            expert_lora_rank=expert_lora_rank,
            gpu_base_fp8_experts=gpu_base_fp8_experts,
            lm_head_chunk_size=lm_head_chunk_size,
            dapo_dynamic_sampling=dapo_dynamic_sampling,
            dapo_oversample_factor=dapo_oversample_factor,
            dapo_oversample_prompts=dapo_oversample_prompts,
            dapo_max_resample_rounds=dapo_max_resample_rounds,
            prompts_file=remote_prompts,
            ckpt_dir=ckpt_dir,
            gpu_mem_util=gpu_mem_util,
            max_model_len=max_model_len,
            pack_max_tokens=pack_max_tokens,
            audit_expert_flips=audit_expert_flips,
        )
        slug = model.rstrip("/").split("/")[-1].lower()
        tag_sfx = f"_{out_tag}" if out_tag else (f"_exp{expert_lora_rank}" if expert_lora_rank > 0 else "")
        local_out = ROOT / "results" / f"grpo_moe_{slug}_{grpo_mode}_s{seed}{tag_sfx}_summary.json"
        local_out.parent.mkdir(parents=True, exist_ok=True)
        local_out.write_text(json.dumps(report, indent=2) + "\n")
        print(f"Saved summary to {local_out}")
        print(json.dumps({k: v for k, v in report.items() if k != "steps_log"}, indent=2))
        return
    if eval_bf16:
        n_eval = eval_samples if eval_samples > 0 else 150
        eval_max_tokens = 1024 if max_tokens == 256 else max_tokens
        report = run_eval_moe_bf16.remote(
            model=model,
            eval_samples=n_eval,
            max_tokens=eval_max_tokens,
            checkpoint_dir=ckpt_dir,
            dataset=eval_dataset,
            eval_datasets=eval_datasets,
            eval_max_tokens_list=eval_max_tokens_list,
        )
        tag_sfx = f"_{out_tag}" if out_tag else ""
        ds_tag = eval_datasets.replace(",", "_") if eval_datasets else eval_dataset
        local_out = ROOT / "results" / f"eval_bf16_{ds_tag}{tag_sfx}_summary.json"
        local_out.parent.mkdir(parents=True, exist_ok=True)
        local_out.write_text(json.dumps(report, indent=2) + "\n")
        print(f"Saved summary to {local_out}")
        print(json.dumps(report, indent=2))
        return
    report = run_moe_audit.remote(model=model, mode=mode, max_tokens=max_tokens)
    slug = model.rstrip("/").split("/")[-1].lower()
    local_out = ROOT / "results" / f"moe_audit_{slug}_{mode}.json"
    local_out.parent.mkdir(parents=True, exist_ok=True)
    local_out.write_text(json.dumps(report, indent=2) + "\n")
    print(f"Saved report to {local_out}")
    print(json.dumps(report, indent=2))
