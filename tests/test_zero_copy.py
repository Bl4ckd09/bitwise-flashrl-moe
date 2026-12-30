"""Unit tests for zero-copy from_vllm_model pointer aliasing in BitwiseQwen3MoEForCausalLM."""

from __future__ import annotations

from types import SimpleNamespace

import torch
import torch.nn as nn

from bitwise_flashrl_moe.bitwise_qwen3_moe import BitwiseQwen3MoEForCausalLM


def _make_mock_vllm_model(num_layers: int = 2, hidden: int = 16, heads: int = 2, kv_heads: int = 1, experts: int = 4, inter: int = 8):
    head_dim = hidden // heads
    q_size = heads * head_dim
    kv_size = kv_heads * head_dim

    layers = nn.ModuleList()
    for _ in range(num_layers):
        layer = nn.Module()
        layer.input_layernorm = nn.Module()
        layer.input_layernorm.weight = nn.Parameter(torch.ones(hidden))
        layer.post_attention_layernorm = nn.Module()
        layer.post_attention_layernorm.weight = nn.Parameter(torch.ones(hidden))

        attn = nn.Module()
        attn.q_norm = nn.Module()
        attn.q_norm.weight = nn.Parameter(torch.ones(head_dim))
        attn.k_norm = nn.Module()
        attn.k_norm.weight = nn.Parameter(torch.ones(head_dim))
        attn.qkv_proj = nn.Module()
        attn.qkv_proj.weight = nn.Parameter(torch.randn(q_size + 2 * kv_size, hidden))
        attn.o_proj = nn.Module()
        attn.o_proj.weight = nn.Parameter(torch.randn(hidden, q_size))
        layer.self_attn = attn

        mlp = nn.Module()
        mlp.gate = nn.Module()
        mlp.gate.weight = nn.Parameter(torch.randn(experts, hidden))
        routed = nn.Module()
        routed.w13_weight = nn.Parameter(torch.randn(experts, 2 * inter, hidden))
        routed.w2_weight = nn.Parameter(torch.randn(experts, hidden, inter))
        mlp.experts = nn.Module()
        mlp.experts.routed_experts = routed
        layer.mlp = mlp
        layers.append(layer)

    inner = nn.Module()
    inner.embed_tokens = nn.Module()
    inner.embed_tokens.weight = nn.Parameter(torch.randn(32, hidden))
    inner.norm = nn.Module()
    inner.norm.weight = nn.Parameter(torch.ones(hidden))
    inner.layers = layers

    model = nn.Module()
    model.model = inner
    model.lm_head = nn.Module()
    model.lm_head.weight = nn.Parameter(torch.randn(32, hidden))
    model.config = SimpleNamespace(
        rms_norm_eps=1e-6,
        num_attention_heads=heads,
        num_key_value_heads=kv_heads,
        head_dim=head_dim,
        hidden_size=hidden,
        rope_theta=1000000.0,
        num_experts_per_tok=2,
        norm_topk_prob=True,
    )
    return model


def test_from_vllm_model_zero_copy_pointers():
    vllm_model = _make_mock_vllm_model()
    trainer = BitwiseQwen3MoEForCausalLM.from_vllm_model(
        vllm_model, lora_rank=4, lora_alpha=8.0, router_lora_rank=2, max_position=64
    )

    # Frozen large buffers MUST share exact storage pointer (zero-copy)
    assert trainer.embed_weight.data_ptr() == vllm_model.model.embed_tokens.weight.data_ptr()
    assert trainer.lm_head_weight.data_ptr() == vllm_model.lm_head.weight.data_ptr()
    for i, (t_layer, v_layer) in enumerate(zip(trainer.layers, vllm_model.model.layers)):
        assert t_layer.w13.data_ptr() == v_layer.mlp.experts.routed_experts.w13_weight.data_ptr()
        assert t_layer.w2.data_ptr() == v_layer.mlp.experts.routed_experts.w2_weight.data_ptr()
        assert t_layer.input_layernorm_w.data_ptr() == v_layer.input_layernorm.weight.data_ptr()
        # Trainable LoRA base_weights MUST be cloned so live vLLM weight sync never mutates base_weight
        assert t_layer.o_proj.base_weight.data_ptr() != v_layer.self_attn.o_proj.weight.data_ptr()
        assert t_layer.gate.base_weight.data_ptr() != v_layer.mlp.gate.weight.data_ptr()


class _MockFp8LinearMethod:
    def apply(self, layer: nn.Module, x: torch.Tensor, bias: torch.Tensor | None = None) -> torch.Tensor:
        w = (layer.weight.to(torch.bfloat16) * layer.weight_scale.to(torch.bfloat16)).t()
        return torch.nn.functional.linear(x, w, bias)


class _MockFp8MoEMethod:
    def apply(self, layer, x, topk_weights, topk_ids, shared_experts, shared_experts_input):
        w13 = layer.w13_weight.to(torch.bfloat16) * layer.w13_weight_scale.to(torch.bfloat16).view(-1, 1, 1)
        w2 = layer.w2_weight.to(torch.bfloat16) * layer.w2_weight_scale.to(torch.bfloat16).view(-1, 1, 1)
        out = torch.zeros_like(x)
        for t in range(x.shape[0]):
            for k in range(topk_ids.shape[1]):
                e = int(topk_ids[t, k])
                gu = torch.nn.functional.linear(x[t : t + 1], w13[e])
                g, u = gu.chunk(2, dim=-1)
                act = torch.nn.functional.silu(g.float()).to(x.dtype) * u
                out[t] += topk_weights[t, k].to(x.dtype) * torch.nn.functional.linear(act, w2[e])[0]
        return out


def _quant_fp8_linear(w_out_in: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    fp8_max = torch.finfo(torch.float8_e4m3fn).max
    s = (w_out_in.abs().max().float() / fp8_max).clamp(min=1e-12)
    q = (w_out_in.float() / s).clamp(-fp8_max, fp8_max).to(torch.float8_e4m3fn).t().contiguous()
    return q, s.view(1)


def _quant_fp8_experts(w: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    fp8_max = torch.finfo(torch.float8_e4m3fn).max
    s = (w.abs().amax(dim=(1, 2)).float() / fp8_max).clamp(min=1e-12)
    q = (w.float() / s[:, None, None]).clamp(-fp8_max, fp8_max).to(torch.float8_e4m3fn).contiguous()
    return q, s


def test_fp8_ste_forward_bit_exact_and_lora_gradients():
    from bitwise_flashrl_moe.bitwise_qwen3_moe import (
        _BitwiseFP8LinearFn,
        _BitwiseFP8MoEExpertsFn,
        _BitwiseFP8QKVFn,
    )

    torch.manual_seed(0)
    t_len, hidden, q_size, kv_size, experts, inter = 6, 16, 16, 8, 4, 8
    x = torch.randn(t_len, hidden, dtype=torch.bfloat16, requires_grad=True)

    # 1. FP8 QKV forward exact + STE LoRA grads
    vllm_qkv = nn.Module()
    q_w, q_s = _quant_fp8_linear(torch.randn(q_size + 2 * kv_size, hidden))
    vllm_qkv.weight = nn.Parameter(q_w, requires_grad=False)
    vllm_qkv.weight_scale = nn.Parameter(q_s, requires_grad=False)
    vllm_qkv.quant_method = _MockFp8LinearMethod()

    aq = nn.Parameter(torch.randn(4, hidden, dtype=torch.bfloat16))
    bq = nn.Parameter(torch.zeros(q_size, 4, dtype=torch.bfloat16))
    ak = nn.Parameter(torch.randn(4, hidden, dtype=torch.bfloat16))
    bk = nn.Parameter(torch.zeros(kv_size, 4, dtype=torch.bfloat16))
    av = nn.Parameter(torch.randn(4, hidden, dtype=torch.bfloat16))
    bv = nn.Parameter(torch.zeros(kv_size, 4, dtype=torch.bfloat16))

    y_ste = _BitwiseFP8QKVFn.apply(x, aq, bq, ak, bk, av, bv, vllm_qkv, q_size, kv_size, 2.0)
    y_ref = vllm_qkv.quant_method.apply(vllm_qkv, x.detach())
    assert torch.equal(y_ste, y_ref), "FP8 QKV STE forward must be bit-identical to vLLM FP8"
    y_ste.sum().backward()
    assert x.grad is not None and torch.isfinite(x.grad).all() and x.grad.abs().sum() > 0
    assert bq.grad is not None and bq.grad.abs().sum() > 0
    assert bk.grad is not None and bk.grad.abs().sum() > 0
    assert bv.grad is not None and bv.grad.abs().sum() > 0

    # 2. FP8 Linear forward exact + STE LoRA grads
    x2 = torch.randn(t_len, hidden, dtype=torch.bfloat16, requires_grad=True)
    vllm_lin = nn.Module()
    lw, ls = _quant_fp8_linear(torch.randn(hidden, hidden))
    vllm_lin.weight = nn.Parameter(lw, requires_grad=False)
    vllm_lin.weight_scale = nn.Parameter(ls, requires_grad=False)
    vllm_lin.quant_method = _MockFp8LinearMethod()
    la = nn.Parameter(torch.randn(4, hidden, dtype=torch.bfloat16))
    lb = nn.Parameter(torch.zeros(hidden, 4, dtype=torch.bfloat16))
    y2 = _BitwiseFP8LinearFn.apply(x2, la, lb, vllm_lin, 2.0)
    assert torch.equal(y2, vllm_lin.quant_method.apply(vllm_lin, x2.detach()))
    y2.sum().backward()
    assert x2.grad is not None and x2.grad.abs().sum() > 0
    assert lb.grad is not None and lb.grad.abs().sum() > 0

    # 3. FP8 MoE experts forward exact + STE grads (x, topk_weights, expert LoRA)
    x3 = torch.randn(t_len, hidden, dtype=torch.bfloat16, requires_grad=True)
    tw = torch.softmax(torch.randn(t_len, 2), dim=-1).requires_grad_(True)
    tids = torch.randint(0, experts, (t_len, 2), dtype=torch.int32)
    routed = nn.Module()
    w13_q, w13_s = _quant_fp8_experts(torch.randn(experts, 2 * inter, hidden))
    w2_q, w2_s = _quant_fp8_experts(torch.randn(experts, hidden, inter))
    routed.w13_weight = nn.Parameter(w13_q, requires_grad=False)
    routed.w13_weight_scale = nn.Parameter(w13_s, requires_grad=False)
    routed.w2_weight = nn.Parameter(w2_q, requires_grad=False)
    routed.w2_weight_scale = nn.Parameter(w2_s, requires_grad=False)
    routed.quant_method = _MockFp8MoEMethod()

    ea13 = nn.Parameter(torch.randn(experts, 2, hidden, dtype=torch.bfloat16))
    eb13 = nn.Parameter(torch.zeros(experts, 2 * inter, 2, dtype=torch.bfloat16))
    ea2 = nn.Parameter(torch.randn(experts, 2, inter, dtype=torch.bfloat16))
    eb2 = nn.Parameter(torch.zeros(experts, hidden, 2, dtype=torch.bfloat16))

    y3 = _BitwiseFP8MoEExpertsFn.apply(x3, tw, tids, ea13, eb13, ea2, eb2, routed, 2.0)
    y3_ref = routed.quant_method.apply(routed, x3.detach(), tw.detach(), tids, None, None)
    assert torch.equal(y3, y3_ref), "FP8 MoE STE forward must be bit-identical to vLLM FP8"
    y3.sum().backward()
    assert x3.grad is not None and x3.grad.abs().sum() > 0
    assert tw.grad is not None and tw.grad.abs().sum() > 0
    assert eb13.grad is not None and eb13.grad.abs().sum() > 0
    assert eb2.grad is not None and eb2.grad.abs().sum() > 0


def test_direct_low_rank_lora_matches_dense_dw():
    from bitwise_flashrl_moe.bitwise_qwen3_moe import (
        moe_experts_backward_loop,
        moe_experts_backward_loop_lora,
    )

    torch.manual_seed(7)
    t_len, hidden, experts, inter, top_k, rank = 12, 16, 4, 8, 2, 4
    scale = 2.0
    x = torch.randn(t_len, hidden, dtype=torch.float32)
    tw = torch.softmax(torch.randn(t_len, top_k, dtype=torch.float32), dim=-1)
    tids = torch.randint(0, experts, (t_len, top_k), dtype=torch.int32)
    w13 = torch.randn(experts, 2 * inter, hidden, dtype=torch.float32)
    w2 = torch.randn(experts, hidden, inter, dtype=torch.float32)
    go = torch.randn(t_len, hidden, dtype=torch.float32)

    a13 = torch.randn(experts, rank, hidden, dtype=torch.float32)
    b13 = torch.randn(experts, 2 * inter, rank, dtype=torch.float32)
    a2 = torch.randn(experts, rank, inter, dtype=torch.float32)
    b2 = torch.randn(experts, hidden, rank, dtype=torch.float32)

    gx_ref, gtw_ref, gw13_ref, gw2_ref = moe_experts_backward_loop(
        x, tw, tids, w13, w2, go, need_x=True, need_w=True, need_w13=True, need_w2=True
    )
    ga13_ref = torch.bmm(b13.transpose(-1, -2), gw13_ref) * scale
    gb13_ref = torch.bmm(gw13_ref, a13.transpose(-1, -2)) * scale
    ga2_ref = torch.bmm(b2.transpose(-1, -2), gw2_ref) * scale
    gb2_ref = torch.bmm(gw2_ref, a2.transpose(-1, -2)) * scale

    gx, gtw, ga13, gb13, ga2, gb2 = moe_experts_backward_loop_lora(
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
    assert torch.allclose(gx, gx_ref, atol=1e-5)
    assert torch.allclose(gtw, gtw_ref, atol=1e-5)
    assert torch.allclose(ga13, ga13_ref, atol=1e-4)
    assert torch.allclose(gb13, gb13_ref, atol=1e-4)
    assert torch.allclose(ga2, ga2_ref, atol=1e-4)
    assert torch.allclose(gb2, gb2_ref, atol=1e-4)


def _make_mock_fp8_vllm_model(num_layers: int = 1):
    vllm_model = _make_mock_vllm_model(num_layers=num_layers, hidden=16, heads=2, kv_heads=1, experts=4, inter=8)
    for layer in vllm_model.model.layers:
        for lin in (layer.self_attn.qkv_proj, layer.self_attn.o_proj, layer.mlp.gate):
            q, s = _quant_fp8_linear(lin.weight.detach())
            lin.weight = nn.Parameter(q, requires_grad=False)
            lin.weight_scale = nn.Parameter(s, requires_grad=False)
            lin.quant_method = _MockFp8LinearMethod()
        routed = layer.mlp.experts.routed_experts
        w13_q, w13_s = _quant_fp8_experts(routed.w13_weight.detach())
        w2_q, w2_s = _quant_fp8_experts(routed.w2_weight.detach())
        routed.w13_weight = nn.Parameter(w13_q, requires_grad=False)
        routed.w13_weight_scale = nn.Parameter(w13_s, requires_grad=False)
        routed.w2_weight = nn.Parameter(w2_q, requires_grad=False)
        routed.w2_weight_scale = nn.Parameter(w2_s, requires_grad=False)
        routed.quant_method = _MockFp8MoEMethod()
        layer.self_attn.rotary_emb = nn.Module()
    return vllm_model


def test_from_vllm_model_fp8_expert_lora_zero_copy():
    vllm_model = _make_mock_fp8_vllm_model()
    routed = vllm_model.model.layers[0].mlp.experts.routed_experts
    trainer = BitwiseQwen3MoEForCausalLM.from_vllm_model(
        vllm_model, lora_rank=4, lora_alpha=8.0, router_lora_rank=2, expert_lora_rank=4, max_position=64
    )
    t_layer = trainer.layers[0]
    assert t_layer.is_fp8 is True
    assert t_layer.expert_lora_rank == 4
    assert t_layer.w13.data_ptr() == routed.w13_weight.data_ptr()
    assert t_layer.w2.data_ptr() == routed.w2_weight.data_ptr()
    assert t_layer.expert_lora_A13.shape == (4, 4, 16)
    assert t_layer.expert_lora_B13.shape == (4, 16, 4)
    assert t_layer.expert_lora_A2.shape == (4, 4, 8)
    assert t_layer.expert_lora_B2.shape == (4, 16, 4)
    base_cpu = t_layer.__dict__["_base_fp8_experts_cpu"]
    assert base_cpu is not None
    assert base_cpu["w13"].device.type == "cpu"
    assert base_cpu["w13"].data_ptr() != routed.w13_weight.data_ptr()


def test_gpu_base_fp8_experts_sync_matches_cpu_base():
    import sys
    from pathlib import Path

    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
    from train_grpo_moe import sync_lora_to_vllm

    keys = ("w13", "w13_scale", "w2", "w2_scale")
    names = ("w13_weight", "w13_weight_scale", "w2_weight", "w2_weight_scale")

    def as_bytes(t):
        return t.detach().contiguous().view(torch.uint8).clone()

    def live(model):
        return [as_bytes(getattr(l.mlp.experts.routed_experts, n)) for l in model.model.layers for n in names]

    def run(gpu_base):
        torch.manual_seed(0)
        model = _make_mock_fp8_vllm_model(num_layers=3)
        if torch.cuda.is_available():
            model.cuda()
        trainer = BitwiseQwen3MoEForCausalLM.from_vllm_model(
            model, lora_rank=4, lora_alpha=8.0, expert_lora_rank=4, max_position=64,
            gpu_base_fp8_experts=gpu_base,
        )
        with torch.no_grad():
            for t_layer in trainer.layers:
                t_layer.expert_lora_B13.normal_()
                t_layer.expert_lora_B2.normal_()

        def load_weights(_):
            for m in model.modules():
                if getattr(m, "weight", None) is not None and m.weight.dtype == torch.bfloat16:
                    m.weight.data.fill_(1.0)

        model.load_weights = load_weights
        llm = SimpleNamespace(
            apply_model=lambda fn: fn(model),
            llm_engine=SimpleNamespace(vllm_config=SimpleNamespace(cache_config=None)),
        )
        before = live(model)
        sync_lora_to_vllm(llm, [], is_fp8=True, trainer=trainer)
        after = live(model)
        sync_lora_to_vllm(llm, [], is_fp8=True, trainer=trainer)
        # Re-syncing from an immutable base must reproduce the same bytes.
        assert all(torch.equal(a, b) for a, b in zip(after, live(model)))
        assert not any(torch.equal(a, b) for a, b in zip(before[::2], after[::2]))
        return model, trainer, before, after

    _, cpu_trainer, _, cpu_after = run(False)
    model, trainer, before, gpu_after = run(True)

    assert all(t.__dict__["_base_fp8_experts_gpu"] is None for t in cpu_trainer.layers)
    snapshot = []
    for t_layer, v_layer in zip(trainer.layers, model.model.layers):
        assert t_layer.__dict__["_base_fp8_experts_cpu"] is None
        base = t_layer.__dict__["_base_fp8_experts_gpu"]
        routed = v_layer.mlp.experts.routed_experts
        for k, n in zip(keys, names):
            w = getattr(routed, n)
            assert base[k].device == w.device
            assert base[k].data_ptr() != w.data_ptr()
            snapshot.append(as_bytes(base[k]))
    assert all(torch.equal(a, b) for a, b in zip(snapshot, before))
    assert all(torch.equal(a, b) for a, b in zip(gpu_after, cpu_after))
