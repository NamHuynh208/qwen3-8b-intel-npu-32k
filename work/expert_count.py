"""Đếm mức dùng expert của Qwen4-35B-A3B theo TỪNG LỚP (để cắt bớt expert ít dùng trong IR OpenVINO).
Chạy trên Kaggle (T4): model gốc bf16 113GB không vừa đĩa/RAM → mỗi lần chỉ nạp 1 lớp, cho cả dữ liệu đi qua, ghi số liệu, bỏ lớp.
Bảng n-gram 41GB (PLE ở lớp 1) KHÔNG tải: embedding n-gram được tính sẵn trên máy bằng model n-gram OpenVINO (work/calib_prep.py).
Số liệu mỗi expert: count (số token chọn), wsum (tổng trọng số router), reap (tổng trọng số × ‖đầu ra expert‖, kiểu REAP).
Kiểm tra: work/expert_count_test.py so cách chạy từng lớp với forward nguyên model trên model tí hon ngẫu nhiên."""
import torch
from torch import nn
from transformers.models.qwen4_moe import modeling_qwen4_moe as M


def patch_experts(stats):
    """Thay forward của Experts (giống bản gốc) để cộng số liệu vào stats[layer_idx]."""

    def forward(self, hidden_states, top_k_index, top_k_weights):
        st = stats.setdefault(self._layer, {k: torch.zeros(self.num_experts, dtype=torch.float64) for k in ("count", "wsum", "reap")})
        final = torch.zeros_like(hidden_states)
        with torch.no_grad():
            mask = nn.functional.one_hot(top_k_index, num_classes=self.num_experts + 1).permute(2, 1, 0)
            hit = torch.greater(mask.sum(dim=(-1, -2)), 0).nonzero()
        for e in hit:
            e = e[0]
            if e == self.num_experts:
                continue
            pos, tok = torch.where(mask[e])
            gate, up = nn.functional.linear(hidden_states[tok], self.gate_up_proj[e]).chunk(2, dim=-1)
            out = nn.functional.linear(self.act_fn(gate) * up, self.down_proj[e])
            w = top_k_weights[tok, pos, None]
            st["count"][e] += len(tok)
            st["wsum"][e] += w.sum().double().cpu()
            st["reap"][e] += (w[:, 0] * out.float().norm(dim=-1)).sum().double().cpu()
            final.index_add_(0, tok, (out * w).to(final.dtype))
        return final

    M.Qwen4MoeTextExperts.forward = forward


class PrecomputedNGram(nn.Module):
    """Thay ple_embedding: trả embedding n-gram đã tính sẵn cho đoạn đang chạy (đặt vào .cur)."""

    def __init__(self):
        super().__init__()
        self.cur = None

    def forward(self, input_ids, cache=None, **kwargs):
        return self.cur


def build_layer(cfg, L, state, device, dtype):
    """Dựng 1 decoder layer từ state dict (khoá bỏ tiền tố 'layers.L.'), bỏ bảng n-gram."""
    with torch.device("meta"):
        layer = M.Qwen4MoeTextDecoderLayer(cfg, L)
    if layer.ple is not None:
        layer.ple.ple_embedding = PrecomputedNGram()
    layer = layer.to_empty(device=device)
    missing = set(layer.state_dict()) - set(state)
    assert not missing, f"lớp {L} thiếu trọng số: {sorted(missing)[:5]}"
    layer.load_state_dict({k: v for k, v in state.items() if k in layer.state_dict()}, strict=True)
    layer.to(dtype).eval()
    layer.mlp.experts._layer = L
    return layer


def chunk_inputs(cfg, ids, rotary, device, dtype):
    """Rotary + mask cho một đoạn [1, T] (không padding, không cache) — giống Qwen4MoeTextModel.forward."""
    T = ids.shape[1]
    dummy = torch.zeros(1, T, cfg.hidden_size, device=device, dtype=dtype)
    pos = torch.arange(T, device=device).view(1, 1, -1).expand(3, 1, -1)
    mk = dict(config=cfg, inputs_embeds=dummy, attention_mask=None, cache=None)
    amask, cmask = M.create_compression_mask(**mk), M.create_recurrent_attention_mask(**mk)
    ple_ids = ids if cmask is None else torch.where(cmask.bool(), ids, cfg.eos_token_id)
    return rotary(dummy, pos), amask, cmask, ple_ids


@torch.no_grad()
def run_layerwise(cfg, chunks, embed_w, ngram, get_state, device, dtype, store_dtype, layers=None, hidden=None, on_layer=None):
    """chunks: list tensor id [1,T]; ngram: list tensor [1,T,ple_embed_dim] (embedding n-gram tính sẵn);
    get_state(L) → state dict của lớp L; hidden: tiếp tục từ trạng thái đã lưu (list tensor CPU) hoặc None.
    Trả list hidden [1,T,hc*H] sau lớp cuối đã chạy."""
    rotary = M.Qwen4MoeTextRotaryEmbedding(config=cfg).to(device)
    if hidden is None:
        hidden = [nn.functional.embedding(c, embed_w).repeat(1, 1, cfg.hc_count).to(store_dtype) for c in chunks]
    for L in layers if layers is not None else range(cfg.num_hidden_layers):
        layer = build_layer(cfg, L, get_state(L), device, dtype)
        for i, ids in enumerate(chunks):
            ids = ids.to(device)
            pe, amask, cmask, ple_ids = chunk_inputs(cfg, ids, rotary, device, dtype)
            if layer.ple is not None:
                layer.ple.ple_embedding.cur = ngram[i].to(device, dtype)
            h = layer(hidden[i].to(device, dtype), position_embeddings=pe, attention_mask=amask,
                      conv_mask=cmask, cache=None, ple_input_ids=ple_ids)
            hidden[i] = h.to("cpu", store_dtype)
        del layer
        if device != "cpu":
            torch.cuda.empty_cache()
        if on_layer:
            on_layer(L, hidden)
    return hidden
