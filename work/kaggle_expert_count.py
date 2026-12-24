"""Chạy trên Kaggle (GPU T4): đếm expert Qwen4-35B-A3B theo từng lớp trên dữ liệu riêng.
Trọng số tải thẳng từ Hugging Face bằng HTTP Range, từng lớp một (không cần đĩa; không tải bảng n-gram 41GB).
Dữ liệu (Kaggle dataset riêng tư): ids.npy, offsets.npy, ngram.npy (từ work/calib_prep.py) + expert_count.py.
Ra: expert_stats.json — mỗi lớp: count / wsum / reap cho 256 expert; ghi lại sau mỗi lớp.
Dùng: python kaggle_expert_count.py <thư_mục_dữ_liệu> [--out expert_stats.json] [--device cuda] [--layers 0-39] [--chunks N]"""
import argparse
import concurrent.futures as cf
import json
import os
import sys
import time
import urllib.request

import numpy as np
import torch
from huggingface_hub import get_safetensors_metadata, hf_hub_download, hf_hub_url

REPO = "Qwen/Qwen4-35B-A3B"
PFX = "model.language_model."
PART = 64 << 20  # tải mỗi tensor thành các mảnh 64MB song song
DT = {"BF16": torch.bfloat16, "F32": torch.float32, "F16": torch.float16, "I64": torch.int64}


def get(url, a, b):
    for k in range(5):  # mạng chập chờn: thử lại
        try:
            r = urllib.request.urlopen(urllib.request.Request(url, headers={"Range": f"bytes={a}-{b}"}), timeout=120).read()
            assert len(r) == b - a + 1, f"thiếu byte {len(r)}/{b - a + 1}"
            return r
        except (OSError, AssertionError):
            if k == 4:
                raise
            time.sleep(2 * (k + 1))


class Remote:
    """Đọc tensor bất kỳ trong repo safetensors qua HTTP Range."""

    def __init__(self):
        self.meta = get_safetensors_metadata(REPO)
        self.hdr = {}
        self.pool = cf.ThreadPoolExecutor(16)

    def tensor(self, name):
        f = self.meta.weight_map[name]
        t = self.meta.files_metadata[f].tensors[name]
        url = hf_hub_url(REPO, f)
        if f not in self.hdr:
            self.hdr[f] = 8 + int.from_bytes(get(url, 0, 7), "little")
        a0, a1 = self.hdr[f] + t.data_offsets[0], self.hdr[f] + t.data_offsets[1]
        buf = bytearray(a1 - a0)
        def part(a):
            b = min(a + PART, a1)
            buf[a - a0:b - a0] = get(url, a, b - 1)
        list(self.pool.map(part, range(a0, a1, PART)))
        return torch.frombuffer(buf, dtype=DT[t.dtype]).reshape(t.shape)

    def layer(self, L):
        p = f"{PFX}layers.{L}."
        names = [k for k in self.meta.weight_map if k.startswith(p) and ".ngram_embedding.shard_" not in k]
        return {k[len(p):]: self.tensor(k) for k in names}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("data")
    ap.add_argument("--out", default="expert_stats.json")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--layers", default="0-39")
    ap.add_argument("--chunks", type=int, default=0, help="chỉ chạy N đoạn đầu (thử nhanh)")
    a = ap.parse_args()
    sys.path.insert(0, a.data)
    import expert_count as ec
    from transformers.models.qwen4_moe.configuration_qwen4_moe import Qwen4MoeTextConfig

    cfg = Qwen4MoeTextConfig(**json.load(open(hf_hub_download(REPO, "config.json")))["text_config"])
    cfg._attn_implementation = "eager"  # đã kiểm bằng expert_count_test.py với eager
    lo, hi = map(int, a.layers.split("-"))
    ids = np.load(os.path.join(a.data, "ids.npy"))
    offs = np.load(os.path.join(a.data, "offsets.npy"))
    ngram = np.load(os.path.join(a.data, "ngram.npy"), mmap_mode="r")
    n = len(offs) - 1 if not a.chunks else a.chunks
    chunks = [torch.from_numpy(ids[offs[i]:offs[i + 1]].astype(np.int64))[None] for i in range(n)]
    ngr = [torch.from_numpy(np.array(ngram[offs[i]:offs[i + 1]]))[None] for i in range(n)]
    print(f"{n} đoạn, {sum(c.shape[1] for c in chunks)} token, lớp {lo}-{hi}, {a.device}", flush=True)

    rem = Remote()
    stats, t0 = {}, time.time()
    ec.patch_experts(stats)
    embed = rem.tensor(PFX + "embed_tokens.weight")

    def get_state(L):
        t = time.time()
        s = rem.layer(L)
        print(f"lớp {L}: tải {sum(v.numel() * v.element_size() for v in s.values()) / 2**30:.2f} GB trong {time.time() - t:.0f}s", flush=True)
        return s

    def done(L, hidden):
        out = {str(k): {kk: vv.tolist() for kk, vv in v.items()} for k, v in sorted(stats.items())}
        json.dump({"repo": REPO, "tokens": int(sum(c.shape[1] for c in chunks)), "layers": out}, open(a.out, "w"))
        c = stats[L]["count"]
        print(f"lớp {L} xong ({time.time() - t0:.0f}s): expert dùng {int((c > 0).sum())}/256, "
              f"64 expert ít nhất chiếm {c.sort().values[:64].sum() / c.sum() * 100:.1f}% lượt", flush=True)

    hidden = ec.run_layerwise(cfg, chunks, embed, ngr, get_state, a.device, torch.float32, torch.bfloat16,
                              layers=range(lo, hi + 1), on_layer=done)
    if hi == cfg.num_hidden_layers - 1:  # tự kiểm: model ghép từng lớp phải đoán đúng token kế tiếp (sai cách ghép → ~0%)
        from transformers.models.qwen4_moe import modeling_qwen4_moe as M
        mixer = M.Qwen4MoeTextGatedResidual(cfg, use_combine=False)
        mixer.load_state_dict({k[len(PFX + "hyper_connection_mixer."):]: v for k, v in
                               ((k, rem.tensor(k)) for k in rem.meta.weight_map if k.startswith(PFX + "hyper_connection_mixer."))})
        mixer = mixer.to(a.device, torch.float32)
        head = rem.tensor("lm_head.weight").to(a.device, torch.float32)
        ok = tot = 0
        with torch.no_grad():
            for c, h in zip(chunks[:8], hidden[:8]):
                for s0 in range(0, c.shape[1] - 1, 512):
                    x = mixer(h[:, s0:s0 + 512].to(a.device, torch.float32))
                    pred = (x @ head.T).argmax(-1).cpu()[0]
                    tgt = c[0, s0 + 1:s0 + 1 + len(pred)]
                    ok += int((pred[:len(tgt)] == tgt).sum())
                    tot += len(tgt)
        print(f"tự kiểm: đoán đúng token kế tiếp {ok / tot * 100:.1f}% ({tot} token) — model chuẩn thường 50-70%", flush=True)
    print(f"XONG {time.time() - t0:.0f}s → {a.out}", flush=True)


if __name__ == "__main__":
    main()
