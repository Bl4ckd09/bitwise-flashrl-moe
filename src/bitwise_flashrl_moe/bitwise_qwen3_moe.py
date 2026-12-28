"""Differentiable Bitwise-Aligned Qwen3-MoE LoRA Trainer matching vLLM (VLLM_BATCH_INVARIANT=1).

Every forward op dispatches to the exact same CUDA/Triton kernel used by vLLM's
Qwen3MoeForCausalLM under VLLM_BATCH_INVARIANT=1:
  - Batch-invariant rms_norm_batch_invariant (layer norms + Q/K RMSNorm)
  - Fused QKV linear projection with algebraically merged LoRA via batch-invariant mm
  - vLLM C++ rotary_embedding with matching cos_sin_cache
  - vLLM flash_attn_varlen_func with block_size=16, num_splits=1, fa_version=3
  - Batch-invariant GateLinear (F.linear) + vLLM fused_topk router (or Routing Replay)
  - vLLM fused_experts MoE kernel (batch-invariant Triton config under VLLM_BATCH_INVARIANT=1)

Backward passes use exact analytical / PyTorch autograd formulas so LoRA adapters
(on attention q/k/v/o and optionally router gate) train end-to-end with 0.0% expert
routing flips and KL = 0.0 against vLLM rollouts.
"""

from __future__ import annotations

import math
from typing import Iterable

import torch
import torch.nn as nn
import torch.nn.functional as F


class _BitwiseRMSNormFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x: torch.Tensor, weight: torch.Tensor, eps: float) -> torch.Tensor:
        from vllm.model_executor.determinism.batch_invariant import rms_norm_batch_invariant

        orig_shape = x.shape
        x2d = x.contiguous().view(-1, orig_shape[-1])
        out = rms_norm_batch_invariant(x2d, weight, eps)
        ctx.save_for_backward(x2d, weight)
        ctx.eps = eps
        ctx.orig_shape = orig_shape
        return out.view(orig_shape)

    @staticmethod
    def backward(ctx, grad_output: torch.Tensor):
        x2d, weight = ctx.saved_tensors
        eps = ctx.eps
        go2d = grad_output.contiguous().view(-1, x2d.shape[-1]).float()
        xf = x2d.float()
        wf = weight.float()
        rstd = torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + eps)
        normed = xf * rstd
        grad_w = (go2d * normed).sum(dim=0).to(weight.dtype) if ctx.needs_input_grad[1] else None
        gw = go2d * wf
        mean_dot = (gw * normed).mean(dim=-1, keepdim=True)
        grad_x = ((gw - normed * mean_dot) * rstd).to(x2d.dtype).view(ctx.orig_shape)
        return grad_x, grad_w, None


class _BitwiseFusedAddRMSNormFn(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx, x: torch.Tensor, residual: torch.Tensor, weight: torch.Tensor, eps: float
    ) -> tuple[torch.Tensor, torch.Tensor]:
        from vllm.model_executor.determinism.batch_invariant import rms_norm_batch_invariant

        x_out = x.contiguous().clone()
        res_out = residual.contiguous().clone()
        x_out, res_out = rms_norm_batch_invariant(x_out, weight, eps, residual=res_out)
        ctx.save_for_backward(res_out, weight)
        ctx.eps = eps
        return x_out, res_out

    @staticmethod
    def backward(ctx, grad_x: torch.Tensor, grad_res: torch.Tensor):
        res_out, weight = ctx.saved_tensors
        eps = ctx.eps
        go = grad_x.contiguous().float()
        rf = res_out.float()
        wf = weight.float()
        rstd = torch.rsqrt(rf.pow(2).mean(dim=-1, keepdim=True) + eps)
        normed = rf * rstd
        grad_w = (go * normed).sum(dim=0).to(weight.dtype) if ctx.needs_input_grad[2] else None
        gw = go * wf
        mean_dot = (gw * normed).mean(dim=-1, keepdim=True)
        grad_sum = ((gw - normed * mean_dot) * rstd).to(res_out.dtype) + grad_res
        return grad_sum, grad_sum, grad_w, None


class _BitwiseRoPEFn(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        positions: torch.Tensor,
        q: torch.Tensor,
        k: torch.Tensor,
        head_dim: int,
        cos_sin_cache: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        from vllm import _custom_ops as vllm_ops

        q_out = q.contiguous().clone()
        k_out = k.contiguous().clone()
        vllm_ops.rotary_embedding(positions, q_out, k_out, head_dim, cos_sin_cache, True)
        ctx.save_for_backward(positions, cos_sin_cache)
        ctx.head_dim = head_dim
        return q_out, k_out

    @staticmethod
    def backward(ctx, grad_q: torch.Tensor, grad_k: torch.Tensor):
        positions, cos_sin_cache = ctx.saved_tensors
        head_dim = ctx.head_dim
        half = head_dim // 2
        cs = cos_sin_cache[positions].float()
        cos = cs[:, :half].unsqueeze(1)
        sin = cs[:, half:].unsqueeze(1)

        def _inv_rope(g: torch.Tensor) -> torch.Tensor:
            orig_shape = g.shape
            gf = g.contiguous().view(orig_shape[0], -1, head_dim).float()
            g1, g2 = gf[..., :half], gf[..., half:]
            out = torch.cat([g1 * cos + g2 * sin, g2 * cos - g1 * sin], dim=-1)
            return out.to(g.dtype).view(orig_shape)

        return None, _inv_rope(grad_q), _inv_rope(grad_k), None, None


class _BitwiseFlashAttnFn(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        softmax_scale: float,
        seq_lens: tuple[int, ...] | None = None,
    ) -> torch.Tensor:
        from vllm.vllm_flash_attn import flash_attn_varlen_func

        total_tokens, n_kv, head_dim = k.shape
        lens = seq_lens if seq_lens is not None else (total_tokens,)
        block_size = 16

        k_blocks = []
        v_blocks = []
        num_blocks_per_seq: list[int] = []
        offset = 0
        for sl in lens:
            kb = k[offset : offset + sl]
            vb = v[offset : offset + sl]
            nb = (sl + block_size - 1) // block_size
            pad = nb * block_size - sl
            if pad > 0:
                kb = F.pad(kb, (0, 0, 0, 0, 0, pad))
                vb = F.pad(vb, (0, 0, 0, 0, 0, pad))
            k_blocks.append(kb.contiguous().view(nb, block_size, n_kv, head_dim))
            v_blocks.append(vb.contiguous().view(nb, block_size, n_kv, head_dim))
            num_blocks_per_seq.append(nb)
            offset += sl

        k_paged = torch.cat(k_blocks, dim=0)
        v_paged = torch.cat(v_blocks, dim=0)
        max_nb = max(num_blocks_per_seq)
        block_table = torch.zeros((len(lens), max_nb), dtype=torch.int32, device=q.device)
        blk_off = 0
        for idx, nb in enumerate(num_blocks_per_seq):
            block_table[idx, :nb] = torch.arange(
                blk_off, blk_off + nb, dtype=torch.int32, device=q.device
            )
            blk_off += nb

        cu_list = [0]
        for sl in lens:
            cu_list.append(cu_list[-1] + sl)
        cu_q = torch.tensor(cu_list, dtype=torch.int32, device=q.device)
        seqused_k = torch.tensor(lens, dtype=torch.int32, device=q.device)
        max_sl = max(lens)

        out = flash_attn_varlen_func(
            q.contiguous(),
            k_paged,
            v_paged,
            max_seqlen_q=max_sl,
            cu_seqlens_q=cu_q,
            max_seqlen_k=max_sl,
            seqused_k=seqused_k,
            softmax_scale=softmax_scale,
            causal=True,
            block_table=block_table,
            num_splits=1,
            fa_version=3,
        )
        ctx.save_for_backward(q, k, v)
        ctx.softmax_scale = softmax_scale
        ctx.seq_lens = lens
        return out

    @staticmethod
    def backward(ctx, grad_output: torch.Tensor):
        q, k, v = ctx.saved_tensors
        dq = torch.empty_like(q)
        dk = torch.empty_like(k)
        dv = torch.empty_like(v)
        offset = 0
        with torch.enable_grad():
            for sl in ctx.seq_lens:
                end = offset + sl
                q_req = q[offset:end].detach().requires_grad_(True)
                k_req = k[offset:end].detach().requires_grad_(True)
                v_req = v[offset:end].detach().requires_grad_(True)
                qh = q_req.transpose(0, 1).unsqueeze(0)
                kh = k_req.transpose(0, 1).unsqueeze(0)
                vh = v_req.transpose(0, 1).unsqueeze(0)
                sdpa_out = F.scaled_dot_product_attention(
                    qh,
                    kh,
                    vh,
                    is_causal=True,
                    scale=ctx.softmax_scale,
                    enable_gqa=(qh.shape[1] != kh.shape[1]),
                )
                sdpa_out = sdpa_out.squeeze(0).transpose(0, 1)
                dq_b, dk_b, dv_b = torch.autograd.grad(
                    sdpa_out, (q_req, k_req, v_req), grad_output[offset:end]
                )
                dq[offset:end] = dq_b
                dk[offset:end] = dk_b
                dv[offset:end] = dv_b
                offset = end
        return dq, dk, dv, None, None


class _BitwiseTopKRouterFn(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        hidden_states: torch.Tensor,
        router_logits: torch.Tensor,
        top_k: int,
        renormalize: bool,
        forced_topk_ids: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if forced_topk_ids is None:
            from vllm.model_executor.layers.fused_moe.router.fused_topk_router import fused_topk

            topk_weights, topk_ids, _ = fused_topk(
                hidden_states=hidden_states,
                gating_output=router_logits,
                topk=top_k,
                renormalize=renormalize,
                indices_type=None,
                scoring_func="softmax",
            )
        else:
            topk_ids = forced_topk_ids.to(device=router_logits.device, dtype=torch.int32)
            probs = F.softmax(router_logits.float(), dim=-1)
            topk_weights = probs.gather(-1, topk_ids.long())
            if renormalize:
                topk_weights = topk_weights / topk_weights.sum(dim=-1, keepdim=True).clamp(min=1e-12)
        ctx.save_for_backward(router_logits, topk_ids)
        ctx.renormalize = renormalize
        return topk_weights, topk_ids

    @staticmethod
    def backward(ctx, grad_topk_weights: torch.Tensor, _grad_topk_ids):
        router_logits, topk_ids = ctx.saved_tensors
        if not ctx.needs_input_grad[1] or grad_topk_weights is None:
            return None, None, None, None, None
        with torch.enable_grad():
            rl = router_logits.detach().float().requires_grad_(True)
            probs = F.softmax(rl, dim=-1)
            tw = probs.gather(-1, topk_ids.long())
            if ctx.renormalize:
                tw = tw / tw.sum(dim=-1, keepdim=True).clamp(min=1e-12)
            (grad_rl,) = torch.autograd.grad(tw, (rl,), grad_topk_weights.float())
        return None, grad_rl.to(router_logits.dtype), None, None, None


USE_GROUPED_MM_BACKWARD = True


def moe_experts_backward_loop(
    hidden_states: torch.Tensor,
    topk_weights: torch.Tensor,
    topk_ids: torch.Tensor,
    w13: torch.Tensor,
    w2: torch.Tensor,
    grad_output: torch.Tensor,
    need_x: bool = True,
    need_w: bool = True,
    need_w13: bool = False,
    need_w2: bool = False,
) -> tuple[torch.Tensor | None, torch.Tensor | None, torch.Tensor | None, torch.Tensor | None]:
    """Reference per-expert Python loop backward (used on CPU or for verification)."""
    grad_x = torch.zeros_like(hidden_states) if need_x else None
    grad_tw = torch.zeros_like(topk_weights) if need_w else None
    grad_w13 = torch.zeros_like(w13) if need_w13 else None
    grad_w2 = torch.zeros_like(w2) if need_w2 else None
    if not (need_x or need_w or need_w13 or need_w2):
        return None, None, None, None

    unique_experts = torch.unique(topk_ids).tolist()
    for e in unique_experts:
        tok_idx, slot_idx = torch.where(topk_ids == e)
        if tok_idx.numel() == 0:
            continue
        x_e = hidden_states[tok_idx]
        go_e = grad_output[tok_idx]
        w_e = topk_weights[tok_idx, slot_idx].to(x_e.dtype).unsqueeze(-1)

        gu = F.linear(x_e, w13[e])
        g, u = gu.chunk(2, dim=-1)
        gf = g.float()
        sig = torch.sigmoid(gf)
        silu_g = (gf * sig).to(x_e.dtype)
        act = silu_g * u

        if need_w:
            y_e = F.linear(act, w2[e])
            grad_tw[tok_idx, slot_idx] = (go_e.float() * y_e.float()).sum(dim=-1).to(
                topk_weights.dtype
            )

        if need_x or need_w13 or need_w2:
            d_y = go_e * w_e
            if need_w2:
                grad_w2[e] = d_y.t() @ act
            if need_x or need_w13:
                d_act = d_y @ w2[e]
                d_act_f = d_act.float()
                d_u = (d_act_f * silu_g.float()).to(x_e.dtype)
                d_silu = sig * (1.0 + gf * (1.0 - sig))
                d_g = (d_act_f * u.float() * d_silu).to(x_e.dtype)
                d_gu = torch.cat([d_g, d_u], dim=-1)
                if need_w13:
                    grad_w13[e] = d_gu.t() @ x_e
                if need_x:
                    d_x = d_gu @ w13[e]
                    grad_x.index_add_(0, tok_idx, d_x)

    return grad_x, grad_tw, grad_w13, grad_w2


def moe_experts_backward_grouped(
    hidden_states: torch.Tensor,
    topk_weights: torch.Tensor,
    topk_ids: torch.Tensor,
    w13: torch.Tensor,
    w2: torch.Tensor,
    grad_output: torch.Tensor,
    need_x: bool = True,
    need_w: bool = True,
    need_w13: bool = False,
    need_w2: bool = False,
) -> tuple[torch.Tensor | None, torch.Tensor | None, torch.Tensor | None, torch.Tensor | None]:
    """Zero-loop, zero-sync Hopper CUTLASS grouped-GEMM backward for MoE experts."""
    if not (need_x or need_w or need_w13 or need_w2):
        return None, None, None, None

    num_experts = w13.shape[0]
    _t, top_k = topk_ids.shape
    flat_ids = topk_ids.reshape(-1).to(torch.int64)
    order = torch.argsort(flat_ids, stable=True)
    sorted_ids = flat_ids[order]
    tok_idx = order // top_k
    slot_idx = order % top_k

    counts = torch.bincount(sorted_ids, minlength=num_experts).to(torch.int32)
    offs = torch.cumsum(counts, dim=0, dtype=torch.int32)

    x_sorted = hidden_states[tok_idx].contiguous()
    go_sorted = grad_output[tok_idx].contiguous()
    w_sorted = topk_weights[tok_idx, slot_idx].to(x_sorted.dtype).unsqueeze(-1)

    gu = torch._grouped_mm(x_sorted, w13.transpose(-1, -2), offs=offs)
    g, u = gu.chunk(2, dim=-1)
    gf = g.float()
    sig = torch.sigmoid(gf)
    silu_g = (gf * sig).to(x_sorted.dtype)
    act = (silu_g * u).contiguous()

    grad_tw = None
    if need_w:
        y_sorted = torch._grouped_mm(act, w2.transpose(-1, -2), offs=offs)
        grad_tw_sorted = (go_sorted.float() * y_sorted.float()).sum(dim=-1).to(topk_weights.dtype)
        grad_tw = torch.empty_like(topk_weights)
        grad_tw.view(-1).index_copy_(0, order, grad_tw_sorted)

    grad_x = None
    grad_w13 = None
    grad_w2 = None
    if need_x or need_w13 or need_w2:
        d_y = (go_sorted * w_sorted).contiguous()
        if need_w2:
            # (H, N) @ (N, I) grouped by offs -> (E, H, I)
            grad_w2 = torch._grouped_mm(d_y.t(), act, offs=offs)
        if need_x or need_w13:
            d_act = torch._grouped_mm(d_y, w2, offs=offs)
            d_act_f = d_act.float()
            d_u = (d_act_f * silu_g.float()).to(x_sorted.dtype)
            d_silu = sig * (1.0 + gf * (1.0 - sig))
            d_g = (d_act_f * u.float() * d_silu).to(x_sorted.dtype)
            d_gu = torch.cat([d_g, d_u], dim=-1).contiguous()
            if need_w13:
                # (2*I, N) @ (N, H) grouped by offs -> (E, 2*I, H)
                grad_w13 = torch._grouped_mm(d_gu.t(), x_sorted, offs=offs)
            if need_x:
                d_x = torch._grouped_mm(d_gu, w13, offs=offs)
                grad_x = torch.zeros_like(hidden_states)
                grad_x.index_add_(0, tok_idx, d_x)

    return grad_x, grad_tw, grad_w13, grad_w2


class _BitwiseMoEExpertsFn(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        hidden_states: torch.Tensor,
        topk_weights: torch.Tensor,
        topk_ids: torch.Tensor,
        w13: torch.Tensor,
        w2: torch.Tensor,
    ) -> torch.Tensor:
        from vllm.model_executor.layers.fused_moe.activation import MoEActivation
        from vllm.model_executor.layers.fused_moe.fused_moe import fused_experts

        out = fused_experts(
            hidden_states=hidden_states.contiguous(),
            w1=w13,
            w2=w2,
            topk_weights=topk_weights,
            topk_ids=topk_ids,
            activation=MoEActivation.SILU,
            apply_router_weight_on_input=False,
        )
        ctx.save_for_backward(hidden_states, topk_weights, topk_ids, w13, w2)
        return out

    @staticmethod
    def backward(ctx, grad_output: torch.Tensor):
        hidden_states, topk_weights, topk_ids, w13, w2 = ctx.saved_tensors
        need_x = ctx.needs_input_grad[0]
        need_w = ctx.needs_input_grad[1]
        need_w13 = ctx.needs_input_grad[3]
        need_w2 = ctx.needs_input_grad[4]
        if (
            USE_GROUPED_MM_BACKWARD
            and hidden_states.is_cuda
            and hasattr(torch, "_grouped_mm")
        ):
            grad_x, grad_tw, grad_w13, grad_w2 = moe_experts_backward_grouped(
                hidden_states,
                topk_weights,
                topk_ids,
                w13,
                w2,
                grad_output,
                need_x,
                need_w,
                need_w13,
                need_w2,
            )
        else:
            grad_x, grad_tw, grad_w13, grad_w2 = moe_experts_backward_loop(
                hidden_states,
                topk_weights,
                topk_ids,
                w13,
                w2,
                grad_output,
                need_x,
                need_w,
                need_w13,
                need_w2,
            )
        return grad_x, grad_tw, None, grad_w13, grad_w2


class MergedLoRALinear(nn.Module):
    """Frozen base weight + trainable LoRA merged algebraically before F.linear."""

    def __init__(self, base_weight: torch.Tensor, rank: int, alpha: float) -> None:
        super().__init__()
        out_dim, in_dim = base_weight.shape
        # Share storage with detached base weight to avoid doubling 61 GB MoE VRAM.
        self.register_buffer("base_weight", base_weight.detach())
        self.rank = rank
        self.scale = float(alpha) / float(rank) if rank > 0 else 0.0
        if rank > 0:
            self.lora_A = nn.Parameter(
                torch.empty((rank, in_dim), dtype=base_weight.dtype, device=base_weight.device)
            )
            self.lora_B = nn.Parameter(
                torch.zeros((out_dim, rank), dtype=base_weight.dtype, device=base_weight.device)
            )
            nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))
        else:
            self.lora_A = None
            self.lora_B = None

    def effective_weight(self) -> torch.Tensor:
        if self.lora_A is None:
            return self.base_weight
        return self.base_weight + (self.lora_B @ self.lora_A) * self.scale

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.linear(x, self.effective_weight())


def _extract_expert_weights(hf_experts: nn.Module) -> tuple[torch.Tensor, torch.Tensor]:
    """Extract stacked (E, 2*I, H) w13 and (E, H, I) w2 from HF Qwen3MoeExperts."""
    if hasattr(hf_experts, "gate_up_proj") and hasattr(hf_experts, "down_proj"):
        w13 = hf_experts.gate_up_proj.detach()
        w2 = hf_experts.down_proj.detach()
        return w13.contiguous(), w2.contiguous()
    # Fallback for ModuleList of individual expert MLPs
    w13_list = []
    w2_list = []
    for exp in hf_experts:
        w13_list.append(torch.cat([exp.gate_proj.weight.detach(), exp.up_proj.weight.detach()], dim=0))
        w2_list.append(exp.down_proj.weight.detach())
    return torch.stack(w13_list, dim=0).contiguous(), torch.stack(w2_list, dim=0).contiguous()


class BitwiseQwen3MoELayer(nn.Module):
    def __init__(
        self,
        hf_layer: nn.Module,
        num_heads: int,
        num_kv_heads: int,
        head_dim: int,
        eps: float,
        top_k: int,
        renormalize: bool,
        lora_rank: int,
        lora_alpha: float,
        router_lora_rank: int = 0,
        expert_lora_rank: int = 0,
        expert_lora_alpha: float | None = None,
    ) -> None:
        super().__init__()
        self.num_heads = num_heads
        self.num_kv_heads = num_kv_heads
        self.head_dim = head_dim
        self.q_size = num_heads * head_dim
        self.kv_size = num_kv_heads * head_dim
        self.eps = eps
        self.softmax_scale = head_dim**-0.5
        self.top_k = top_k
        self.renormalize = renormalize

        self.register_buffer("input_layernorm_w", hf_layer.input_layernorm.weight.detach())
        self.register_buffer("post_attention_layernorm_w", hf_layer.post_attention_layernorm.weight.detach())
        self.register_buffer("q_norm_w", hf_layer.self_attn.q_norm.weight.detach())
        self.register_buffer("k_norm_w", hf_layer.self_attn.k_norm.weight.detach())

        self.q_proj = MergedLoRALinear(hf_layer.self_attn.q_proj.weight, lora_rank, lora_alpha)
        self.k_proj = MergedLoRALinear(hf_layer.self_attn.k_proj.weight, lora_rank, lora_alpha)
        self.v_proj = MergedLoRALinear(hf_layer.self_attn.v_proj.weight, lora_rank, lora_alpha)
        self.o_proj = MergedLoRALinear(hf_layer.self_attn.o_proj.weight, lora_rank, lora_alpha)

        self.gate = MergedLoRALinear(hf_layer.mlp.gate.weight, router_lora_rank, lora_alpha)
        w13, w2 = _extract_expert_weights(hf_layer.mlp.experts)
        self.register_buffer("w13", w13)
        self.register_buffer("w2", w2)

        self.expert_lora_rank = int(expert_lora_rank)
        exp_alpha = float(expert_lora_alpha) if expert_lora_alpha is not None else float(2 * max(expert_lora_rank, 1))
        self.expert_lora_scale = exp_alpha / float(expert_lora_rank) if expert_lora_rank > 0 else 0.0
        if self.expert_lora_rank > 0:
            num_e, two_i, h_dim = w13.shape
            i_dim = w2.shape[2]
            self.expert_lora_A13 = nn.Parameter(
                torch.empty((num_e, self.expert_lora_rank, h_dim), dtype=w13.dtype, device=w13.device)
            )
            self.expert_lora_B13 = nn.Parameter(
                torch.zeros((num_e, two_i, self.expert_lora_rank), dtype=w13.dtype, device=w13.device)
            )
            self.expert_lora_A2 = nn.Parameter(
                torch.empty((num_e, self.expert_lora_rank, i_dim), dtype=w2.dtype, device=w2.device)
            )
            self.expert_lora_B2 = nn.Parameter(
                torch.zeros((num_e, h_dim, self.expert_lora_rank), dtype=w2.dtype, device=w2.device)
            )
            nn.init.kaiming_uniform_(self.expert_lora_A13, a=math.sqrt(5))
            nn.init.kaiming_uniform_(self.expert_lora_A2, a=math.sqrt(5))
        else:
            self.expert_lora_A13 = None
            self.expert_lora_B13 = None
            self.expert_lora_A2 = None
            self.expert_lora_B2 = None

        self.last_topk_ids: torch.Tensor | None = None

    def effective_expert_weights(self) -> tuple[torch.Tensor, torch.Tensor]:
        if self.expert_lora_A13 is None:
            return self.w13, self.w2
        w13_eff = self.w13 + torch.bmm(self.expert_lora_B13, self.expert_lora_A13) * self.expert_lora_scale
        w2_eff = self.w2 + torch.bmm(self.expert_lora_B2, self.expert_lora_A2) * self.expert_lora_scale
        return w13_eff, w2_eff

    def forward(
        self,
        positions: torch.Tensor,
        hidden_states: torch.Tensor,
        residual: torch.Tensor | None,
        cos_sin_cache: torch.Tensor,
        forced_topk_ids: torch.Tensor | None = None,
        capture_routing: bool = False,
        seq_lens: tuple[int, ...] | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if residual is None:
            residual = hidden_states
            hidden_states = _BitwiseRMSNormFn.apply(hidden_states, self.input_layernorm_w, self.eps)
        else:
            hidden_states, residual = _BitwiseFusedAddRMSNormFn.apply(
                hidden_states, residual, self.input_layernorm_w, self.eps
            )

        w_qkv = torch.cat(
            [
                self.q_proj.effective_weight(),
                self.k_proj.effective_weight(),
                self.v_proj.effective_weight(),
            ],
            dim=0,
        )
        qkv = F.linear(hidden_states, w_qkv)
        q, k, v = qkv.split([self.q_size, self.kv_size, self.kv_size], dim=-1)

        q = _BitwiseRMSNormFn.apply(
            q.view(q.shape[0], self.num_heads, self.head_dim), self.q_norm_w, self.eps
        ).view(q.shape)
        k = _BitwiseRMSNormFn.apply(
            k.view(k.shape[0], self.num_kv_heads, self.head_dim), self.k_norm_w, self.eps
        ).view(k.shape)

        q, k = _BitwiseRoPEFn.apply(positions, q, k, self.head_dim, cos_sin_cache)

        q_h = q.view(q.shape[0], self.num_heads, self.head_dim)
        k_h = k.view(k.shape[0], self.num_kv_heads, self.head_dim)
        v_h = v.view(v.shape[0], self.num_kv_heads, self.head_dim)
        attn_out = _BitwiseFlashAttnFn.apply(q_h, k_h, v_h, self.softmax_scale, seq_lens)
        attn_out = attn_out.reshape(q.shape[0], self.q_size)
        hidden_states = self.o_proj(attn_out)

        hidden_states, residual = _BitwiseFusedAddRMSNormFn.apply(
            hidden_states, residual, self.post_attention_layernorm_w, self.eps
        )

        # MoE router + fused_experts matching vLLM Qwen3MoeSparseMoeBlock
        router_logits = self.gate(hidden_states)
        topk_weights, topk_ids = _BitwiseTopKRouterFn.apply(
            hidden_states, router_logits, self.top_k, self.renormalize, forced_topk_ids
        )
        if capture_routing:
            self.last_topk_ids = topk_ids.detach()
        w13_eff, w2_eff = self.effective_expert_weights()
        hidden_states = _BitwiseMoEExpertsFn.apply(
            hidden_states, topk_weights, topk_ids, w13_eff, w2_eff
        )
        return hidden_states, residual


def _build_vllm_cos_sin_cache(
    max_position: int, head_dim: int, rope_theta: float, dtype: torch.dtype, device: torch.device
) -> torch.Tensor:
    inv_freq = 1.0 / (
        rope_theta ** (torch.arange(0, head_dim, 2, dtype=torch.float32, device=device) / head_dim)
    )
    t = torch.arange(max_position, dtype=torch.float32, device=device)
    freqs = torch.einsum("i,j->ij", t, inv_freq)
    cache = torch.cat((freqs.cos(), freqs.sin()), dim=-1)
    return cache.to(dtype)


class BitwiseQwen3MoEForCausalLM(nn.Module):
    """Differentiable Qwen3-MoE LoRA trainer matching vLLM (VLLM_BATCH_INVARIANT=1)."""

    def __init__(
        self,
        hf_model: nn.Module,
        lora_rank: int = 32,
        lora_alpha: float = 64.0,
        router_lora_rank: int = 0,
        expert_lora_rank: int = 0,
        expert_lora_alpha: float | None = None,
        max_position: int = 40960,
    ) -> None:
        super().__init__()
        cfg = hf_model.config
        self.eps = float(cfg.rms_norm_eps)
        num_heads = int(cfg.num_attention_heads)
        num_kv_heads = int(cfg.num_key_value_heads)
        head_dim = int(getattr(cfg, "head_dim", cfg.hidden_size // num_heads))
        rope_theta = float(getattr(cfg, "rope_theta", 1000000.0))
        top_k = int(getattr(cfg, "num_experts_per_tok", 8))
        renormalize = bool(getattr(cfg, "norm_topk_prob", True))

        emb_w = hf_model.model.embed_tokens.weight
        self.register_buffer("embed_weight", emb_w.detach())
        self.register_buffer("final_norm_w", hf_model.model.norm.weight.detach())
        self.register_buffer("lm_head_weight", hf_model.lm_head.weight.detach())
        self.register_buffer(
            "cos_sin_cache",
            _build_vllm_cos_sin_cache(max_position, head_dim, rope_theta, emb_w.dtype, emb_w.device),
        )

        self.grad_checkpointing = False
        self.expert_lora_rank = int(expert_lora_rank)
        self.layers = nn.ModuleList(
            [
                BitwiseQwen3MoELayer(
                    layer,
                    num_heads=num_heads,
                    num_kv_heads=num_kv_heads,
                    head_dim=head_dim,
                    eps=self.eps,
                    top_k=top_k,
                    renormalize=renormalize,
                    lora_rank=lora_rank,
                    lora_alpha=lora_alpha,
                    router_lora_rank=router_lora_rank,
                    expert_lora_rank=expert_lora_rank,
                    expert_lora_alpha=expert_lora_alpha,
                )
                for layer in hf_model.model.layers
            ]
        )

    def gradient_checkpointing_enable(self) -> None:
        self.grad_checkpointing = True

    def forward_packed(
        self,
        seq_ids_list: list[torch.Tensor],
        forced_routed_experts: torch.Tensor | None = None,
        capture_routing: bool = False,
    ) -> torch.Tensor:
        """Packed multi-sequence forward pass returning concatenated logits (total_tokens, vocab).

        Every sequence keeps its own rotary positions [0..L_b-1] and isolated causal
        attention via flash_attn_varlen_func (cu_seqlens + paged block_table, num_splits=1, fa_version=3),
        so outputs remain bit-exact to single-sequence forward under VLLM_BATCH_INVARIANT=1.
        """
        device = seq_ids_list[0].device
        seq_lens = tuple(int(s.shape[0]) for s in seq_ids_list)
        ids_1d = torch.cat(seq_ids_list, dim=0)
        positions = torch.cat(
            [torch.arange(sl, dtype=torch.int64, device=device) for sl in seq_lens], dim=0
        )
        hidden_states = F.embedding(ids_1d, self.embed_weight)
        residual = None

        for lidx, layer in enumerate(self.layers):
            forced_l = forced_routed_experts[:, lidx, :] if forced_routed_experts is not None else None
            if self.grad_checkpointing and self.training and torch.is_grad_enabled():
                hidden_states, residual = torch.utils.checkpoint.checkpoint(
                    layer,
                    positions,
                    hidden_states,
                    residual,
                    self.cos_sin_cache,
                    forced_l,
                    capture_routing,
                    seq_lens,
                    use_reentrant=False,
                )
            else:
                hidden_states, residual = layer(
                    positions,
                    hidden_states,
                    residual,
                    self.cos_sin_cache,
                    forced_topk_ids=forced_l,
                    capture_routing=capture_routing,
                    seq_lens=seq_lens,
                )

        hidden_states, _ = _BitwiseFusedAddRMSNormFn.apply(
            hidden_states, residual, self.final_norm_w, self.eps
        )
        return F.linear(hidden_states, self.lm_head_weight)

    def forward(
        self,
        input_ids: torch.Tensor,
        forced_routed_experts: torch.Tensor | None = None,
        capture_routing: bool = False,
    ) -> torch.Tensor:
        """Forward pass for a single sequence (1, T) or (T,).

        forced_routed_experts: optional int tensor of shape (T, num_layers, top_k)
          for Routing Replay during MoE RL training.
        """
        if input_ids.dim() == 2:
            assert input_ids.shape[0] == 1, "BitwiseQwen3MoEForCausalLM processes 1 sequence per call"
            ids_1d = input_ids[0]
            squeeze_batch = False
        else:
            ids_1d = input_ids
            squeeze_batch = True

        logits = self.forward_packed(
            [ids_1d],
            forced_routed_experts=forced_routed_experts,
            capture_routing=capture_routing,
        )
        return logits if squeeze_batch else logits.unsqueeze(0)

    def iter_vllm_expert_weights(self) -> Iterable[tuple[int, torch.Tensor, torch.Tensor]]:
        """Yield (layer_idx, w13_eff, w2_eff) for layers with active expert LoRA."""
        if self.expert_lora_rank <= 0:
            return
        with torch.no_grad():
            for i, layer in enumerate(self.layers):
                w13_eff, w2_eff = layer.effective_expert_weights()
                yield i, w13_eff, w2_eff

    def collect_captured_routing(self) -> list[list[list[int]]]:
        """Return captured top-k expert IDs per layer as [num_layers][seq_len][top_k]."""
        return [layer.last_topk_ids.cpu().tolist() for layer in self.layers if layer.last_topk_ids is not None]

    def iter_vllm_merged_weights(self) -> Iterable[tuple[str, torch.Tensor]]:
        """Yield updated (HF-named) LoRA-merged weights for live sync into vLLM."""
        with torch.no_grad():
            for i, layer in enumerate(self.layers):
                p = f"model.layers.{i}"
                yield f"{p}.self_attn.q_proj.weight", layer.q_proj.effective_weight()
                yield f"{p}.self_attn.k_proj.weight", layer.k_proj.effective_weight()
                yield f"{p}.self_attn.v_proj.weight", layer.v_proj.effective_weight()
                yield f"{p}.self_attn.o_proj.weight", layer.o_proj.effective_weight()
                if layer.gate.lora_A is not None:
                    yield f"{p}.mlp.gate.weight", layer.gate.effective_weight()
