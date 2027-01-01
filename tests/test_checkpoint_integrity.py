from types import SimpleNamespace as NS
from unittest.mock import Mock

import pytest
import torch

from scripts.eval_moe_bf16 import apply_weights, merge_lora_delta, merged_weights_from_ckpt


@pytest.mark.parametrize("projection", ["q_proj", "gate"])
@pytest.mark.parametrize("fault", ["row", "column", "missing", "rank", "disabled"])
def test_malformed_linear_pair(projection, fault):
    path = "self_attn.q_proj" if projection == "q_proj" else "mlp.gate"
    base = {f"model.layers.0.{path}.weight": torch.zeros(3, 4)}
    prefix = f"layers.0.{projection}.lora_"
    sd = {prefix + "A": torch.ones(2, 4), prefix + "B": torch.ones(3, 2)}
    ckpt = dict(state_dict=sd, lora_rank=0, router_lora_rank=0, lora_alpha=6)
    rank_key = "lora_rank" if projection == "q_proj" else "router_lora_rank"
    ckpt[rank_key] = 2
    assert torch.all(merged_weights_from_ckpt(base, ckpt)[0][1] == 6)
    if fault == "row":
        sd[prefix + "B"] = torch.ones(1, 2)
    elif fault == "column":
        sd[prefix + "A"] = torch.ones(2, 1)
    elif fault == "missing":
        sd.pop(prefix + "B")
    else:
        ckpt[rank_key] = 4 if fault == "rank" else 0
    with pytest.raises(ValueError, match=projection):
        merged_weights_from_ckpt(base, ckpt)


@pytest.mark.parametrize("invalid", [None, -1, 2.5, True])
def test_require_explicit_attention_rank(invalid):
    ckpt = dict(state_dict={}, router_lora_rank=0, lora_alpha=6)
    if invalid is not None:
        ckpt["lora_rank"] = invalid
    with pytest.raises(ValueError, match="lora_rank"):
        merged_weights_from_ckpt({"model.layers.0.self_attn.q_proj.weight": torch.zeros(3, 4)}, ckpt)


def test_enabled_router_requires_a_target():
    ckpt = dict(state_dict={}, lora_rank=0, router_lora_rank=2, lora_alpha=6)
    with pytest.raises(ValueError, match="router"):
        merged_weights_from_ckpt({"model.layers.0.self_attn.q_proj.weight": torch.zeros(3, 4)}, ckpt)


def test_direct_merge_cannot_broadcast():
    with pytest.raises(ValueError):
        merge_lora_delta(torch.zeros(3, 4), torch.ones(2, 4), torch.ones(1, 2), 1.0)


def expert_fixture():
    base = [(torch.zeros(2, 6, 4), torch.zeros(2, 4, 3))]
    sd = {f"layers.0.expert_lora_{key}": torch.ones(shape) for key, shape in {
        "A13": (2, 2, 4), "B13": (2, 6, 2), "A2": (2, 2, 3), "B2": (2, 4, 2)
    }.items()}
    return base, dict(state_dict=sd, expert_lora_rank=2)


@pytest.mark.parametrize("fault", ["missing", "row", "expert_count", "rank", "no_snapshot"])
def test_invalid_experts_rejected_before_loading_any_weights(fault):
    base, ckpt = expert_fixture()
    sd = ckpt["state_dict"]
    if fault == "missing":
        sd.pop("layers.0.expert_lora_A2")
    elif fault == "row":
        sd["layers.0.expert_lora_B2"] = torch.ones(2, 1, 2)
    elif fault == "expert_count":
        sd["layers.0.expert_lora_B13"] = torch.ones(1, 6, 2)
        sd["layers.0.expert_lora_A13"] = torch.ones(1, 2, 4)
    elif fault == "rank":
        ckpt["expert_lora_rank"] = 4
    else:
        base = None
    llm = Mock()
    with pytest.raises(ValueError, match="expert"):
        apply_weights(llm, [], base, ckpt)
    llm.apply_model.assert_not_called()
    llm.reset_prefix_cache.assert_not_called()


def test_experts_merge_and_reset_for_next_checkpoint():
    base, ckpt = expert_fixture()
    routed = NS(w13_weight=torch.empty_like(base[0][0]), w2_weight=torch.empty_like(base[0][1]))
    layer = NS(mlp=NS(experts=NS(routed_experts=routed)))
    model = NS(model=NS(layers=[layer]), load_weights=Mock())
    llm = NS(apply_model=lambda fn: fn(model), reset_prefix_cache=Mock())
    apply_weights(llm, [], base, ckpt)
    assert torch.all(routed.w13_weight == 4) and torch.all(routed.w2_weight == 4)
    apply_weights(llm, [], base, dict(state_dict={}, expert_lora_rank=0))
    assert torch.all(routed.w13_weight == 0) and torch.all(routed.w2_weight == 0)
