"""Đếm expert Qwen4 ngay trên máy bằng IR OpenVINO (GPU) — thay Kaggle khi hàng chờ GPU quá lâu.
Lấy đầu ra router mỗi lớp (ScatterElementsUpdate [T,256] = trọng số top-8 đã chuẩn hoá) làm output, bỏ logits.
Ra count + wsum (không có reap: cần output từng expert; trên số Kaggle lần 1, top-K theo wsum trùng 97-98% với reap).
Dữ liệu: thư mục có ids.npy/offsets.npy/ngram.npy (calib_prep.py). Đoạn dài chạy từng mảnh PIECE token, giữ state KV.
Dùng: .venv-ovnightly/Scripts/python work/ov_expert_count.py <thư_mục_dữ_liệu>... --out stats.json"""
import argparse
import json
import os
import re
import sys
import time

import numpy as np

MODEL = "models/qwen4-35b-a3b-ov"
PIECE = 1024


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("data", nargs="+")
    ap.add_argument("--out", required=True)
    ap.add_argument("--chunks", type=int, default=0, help="chỉ N đoạn đầu mỗi thư mục (thử nhanh)")
    a = ap.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")
    import openvino as ov
    core = ov.Core()
    m = core.read_model(f"{MODEL}/openvino_language_model.xml")
    route = {}
    for n in m.get_ops():
        if n.get_type_name() == "ScatterElementsUpdate" and (mt := re.search(r"layers\.(\d+)\.mlp\.experts/", n.get_friendly_name())):
            route[int(mt.group(1))] = n.output(0)
    assert sorted(route) == list(range(40)), f"không đủ 40 router: {sorted(route)}"
    m = ov.Model([route[L] for L in range(40)], m.get_sinks(), m.get_parameters(), "router_only")
    emb = core.compile_model(f"{MODEL}/openvino_text_embeddings_model.xml", "CPU")
    t0 = time.time()
    req = core.compile_model(m, "GPU").create_infer_request()
    print(f"nạp {time.time() - t0:.0f}s", flush=True)
    count, wsum, tok = np.zeros((40, 256)), np.zeros((40, 256)), 0
    for d in a.data:
        ids, offs = np.load(f"{d}/ids.npy"), np.load(f"{d}/offsets.npy")
        ngram = np.load(f"{d}/ngram.npy", mmap_mode="r")
        n = len(offs) - 1 if not a.chunks else a.chunks
        for i in range(n):
            s, e = offs[i], offs[i + 1]
            req.reset_state()
            for p in range(s, e, PIECE):  # nối tiếp trong cùng đoạn: state KV/DeltaNet giữ nguyên
                q = min(p + PIECE, e)
                x = ids[p:q].astype(np.int64)[None]
                r = req.infer({"inputs_embeds": emb({"input": x})["inputs_embeds"],
                               "attention_mask": np.ones((1, q - s), np.int64),
                               "position_ids": np.broadcast_to(np.arange(p - s, q - s, dtype=np.int64), (4, 1, q - p)).copy(),
                               "ngram_embeddings": np.asarray(ngram[p:q], np.float32)[None, :, None, :],
                               "beam_idx": np.zeros(1, np.int32)})
                for L in range(40):
                    w = r[L].reshape(-1, 256)
                    assert w.shape[0] == q - p and ((w > 0).sum(1) == 8).all(), f"lớp {L}: router không phải top-8 {w.shape}"
                    count[L] += (w > 0).sum(0)
                    wsum[L] += w.sum(0)
            tok += e - s
        print(f"{d}: xong {n} đoạn, tổng {tok} token, {time.time() - t0:.0f}s", flush=True)
    json.dump({"repo": MODEL, "tokens": int(tok), "sources": a.data,
               "layers": {str(L): {"count": count[L].tolist(), "wsum": wsum[L].tolist()} for L in range(40)}}, open(a.out, "w"))
    print(f"XONG → {a.out}")


if __name__ == "__main__":
    main()
