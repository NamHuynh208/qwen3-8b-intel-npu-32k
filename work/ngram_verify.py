"""Kiểm chứng embedding n-gram tính bằng OpenVINO (int8, work/calib/ngram.npy) khớp bảng gốc bf16 của Qwen/Qwen4-35B-A3B.
Tính chỉ số dòng bằng chính code transformers, chỉ tải đúng các dòng đó qua HTTP Range (không tải bảng 41GB).
Dùng: <venv có transformers 5.26 + torch> work/ngram_verify.py [số_token=24]"""
import json
import os
import sys

import urllib.request
import numpy as np
import torch
from huggingface_hub import get_safetensors_metadata, hf_hub_download, hf_hub_url
from torch import nn
from transformers.models.qwen4_moe import modeling_qwen4_moe as M
from transformers.models.qwen4_moe.configuration_qwen4_moe import Qwen4MoeTextConfig

REPO = "Qwen/Qwen4-35B-A3B"
N = int(sys.argv[1]) if len(sys.argv) > 1 else 24
DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "calib")
PFX = "model.language_model.layers.1.ple.ple_embedding.ngram_embedding.shard_"


def get(url, a, b):
    return urllib.request.urlopen(urllib.request.Request(url, headers={"Range": f"bytes={a}-{b}"}), timeout=60).read()


class Grab(nn.Module):  # thay bảng embedding: chỉ giữ lại chỉ số dòng
    def __init__(self):
        super().__init__()
        self.weight = torch.zeros(1)  # forward gốc đọc .weight.device

    def forward(self, ids):
        self.ids = ids
        return torch.zeros(*ids.shape, 128)


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    cfg = Qwen4MoeTextConfig(**json.load(open(hf_hub_download(REPO, "config.json")))["text_config"])
    real_emb = nn.Embedding
    nn.Embedding = lambda *a, **k: Grab()  # không cấp phát bảng 41GB
    ng = M.Qwen4MoeTextNGramEmbedding(cfg, cfg.ple_embed_dim, layer_idx=1, ple_layer_index=0)
    nn.Embedding = real_emb
    ids = torch.from_numpy(np.load(os.path.join(DIR, "ids.npy"))[:N].astype(np.int64))[None]
    ng(ids, None)
    rows = ng.ngram_embedding.ids[0]  # [N, 16 head]
    ov = np.load(os.path.join(DIR, "ngram.npy"), mmap_mode="r")[:N].astype(np.float32).reshape(N, 16, 128)

    meta = get_safetensors_metadata(REPO)
    shards = sorted((k for k in meta.weight_map if k.startswith(PFX)), key=lambda k: int(k[len(PFX):].split(".")[0]))
    starts, n0 = [], 0
    for k in shards:
        info = meta.files_metadata[meta.weight_map[k]]
        t = info.tensors[k]
        starts.append((n0, k, info, t))
        n0 += t.shape[0]
    print(f"{len(shards)} shard, tổng {n0} dòng × {t.shape[1]} ({t.dtype})")
    cos = []
    for i in range(N):
        for h in range(16):
            r = int(rows[i, h])
            s0, k, info, t = max((s for s in starts if s[0] <= r), key=lambda s: s[0])
            f = meta.weight_map[k]
            header = 8 + int.from_bytes(get(hf_hub_url(REPO, f), 0, 7), "little")
            a = header + t.data_offsets[0] + (r - s0) * 128 * 2
            ref = torch.frombuffer(bytearray(get(hf_hub_url(REPO, f), a, a + 255)), dtype=torch.bfloat16).float().numpy()
            o = ov[i, h]
            cos.append(float(o @ ref / (np.linalg.norm(o) * np.linalg.norm(ref) + 1e-9)))
    cos = np.array(cos)
    print(f"cosine OV vs gốc: min {cos.min():.4f}, trung bình {cos.mean():.4f} ({len(cos)} vector)")
    assert cos.min() > 0.98, "n-gram OpenVINO KHÔNG khớp bảng gốc"
    print("OK")
