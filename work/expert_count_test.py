"""Kiểm tra work/expert_count.py: chạy từng lớp phải ra cùng hidden + cùng số liệu expert như forward nguyên model.
Dùng model Qwen4 tí hon trọng số ngẫu nhiên (CPU, float32). Chạy: <venv có transformers 5.26 + torch> work/expert_count_test.py"""
import os
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import expert_count as ec
from transformers.models.qwen4_moe import modeling_qwen4_moe as M
from transformers.models.qwen4_moe.configuration_qwen4_moe import Qwen4MoeTextConfig

torch.manual_seed(0)
cfg = Qwen4MoeTextConfig(
    vocab_size=500, hidden_size=64, num_hidden_layers=4, num_attention_heads=4, num_key_value_heads=2, head_dim=32,
    linear_key_head_dim=16, linear_value_head_dim=16, linear_num_key_heads=2, linear_num_value_heads=4,
    moe_intermediate_size=32, shared_expert_intermediate_size=32, num_experts=16, num_experts_per_tok=4,
    layer_types=["linear_attention", "linear_attention", "linear_attention", "full_attention"],
    hc_count=4, hc_lowrank=16, ple_layer_ids=[2], ple_embed_dim=64, ngram_vocab_size_base=1000, heads_per_ngram=4,
    split_ngram_parts=1, indexer_n_heads=2, indexer_head_dim=16, indexer_budget=64, eos_token_id=499, bos_token_id=499,
    rope_parameters={"mrope_interleaved": True, "mrope_section": [2, 2, 0], "partial_rotary_factor": 0.25,
                     "rope_theta": 10000, "rope_type": "default"},
)
cfg._attn_implementation = "eager"
model = M.Qwen4MoeTextModel(cfg).eval()
with torch.no_grad():  # init mặc định để router/expert = 0 → cho ngẫu nhiên để có định tuyến thật
    for n, p in model.named_parameters():
        if p.dtype.is_floating_point and p.abs().sum() == 0:
            p.normal_(0, 0.05)
chunks = [torch.randint(0, 499, (1, T)) for T in (37, 150, 9)]

# 1) chuẩn: forward nguyên model từng đoạn, bắt hidden sau lớp cuối
ref_stats, out = {}, {}
ec.patch_experts(ref_stats)
for L, layer in enumerate(model.layers):
    layer.mlp.experts._layer = L
model.layers[-1].register_forward_hook(lambda m, i, o: out.__setitem__("h", o))
ref = []
with torch.no_grad():
    for c in chunks:
        model(input_ids=c, use_cache=False)
        ref.append(out["h"])

# 2) từng lớp, n-gram tính sẵn bằng chính ple_embedding của model
ple_layer = cfg.ple_layer_ids[0] - 1
with torch.no_grad():
    ngram = [model.layers[ple_layer].ple.ple_embedding(c, None) for c in chunks]
sd = model.state_dict()
get_state = lambda L: {k[len(f"layers.{L}."):]: v for k, v in sd.items() if k.startswith(f"layers.{L}.")}
lw_stats = {}
ec.patch_experts(lw_stats)
hid = ec.run_layerwise(cfg, chunks, model.embed_tokens.weight, ngram, get_state, "cpu", torch.float32, torch.float32)

for r, h in zip(ref, hid):
    d = (r - h).abs().max().item()
    assert d < 1e-4, f"hidden lệch {d}"
for L in ref_stats:
    for k in ("count", "wsum", "reap"):
        assert torch.allclose(ref_stats[L][k], lw_stats[L][k], rtol=1e-4, atol=1e-6), (L, k, ref_stats[L][k], lw_stats[L][k])
print("OK: hidden khớp, số liệu expert khớp ở", len(ref_stats), "lớp; count lớp 0:", lw_stats[0]["count"].tolist())
