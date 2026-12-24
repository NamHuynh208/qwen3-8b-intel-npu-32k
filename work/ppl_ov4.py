"""Perplexity + top-1 của Qwen4-35B-A3B OpenVINO (bản gốc hoặc bản cắt expert) trên văn bản giữ riêng, chạy GPU.
Gọi thẳng language model stateful (không qua GenAI) để lấy logits mọi vị trí. So 2 model: chạy lần lượt (không đủ RAM nạp cùng lúc),
lần sau truyền --ref <file .npz của lần trước> để tính tỉ lệ trùng top-1 với bản gốc.
Dùng: .venv-ovnightly/Scripts/python work/ppl_ov4.py <model_dir> [--ref ref.npz] [--k 40] [--seq 512]"""
import argparse
import json
import math
import os
import time

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
EOS = 248044


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("model")
    ap.add_argument("--ref")
    ap.add_argument("--k", type=int, default=40)
    ap.add_argument("--seq", type=int, default=512)
    a = ap.parse_args()
    import openvino as ov
    import openvino_genai as g
    tok = g.Tokenizer(a.model)
    t = json.load(open(os.path.join(ROOT, "work", "texts.json"), encoding="utf-8"))
    sets = {"vi": t["vi"][-a.k:], "en": t["en_test"][:a.k]}  # wiki vi/en, không nằm trong dữ liệu đếm expert
    core = ov.Core()
    emb = core.compile_model(f"{a.model}/openvino_text_embeddings_model.xml", "CPU")
    ngr = core.compile_model(f"{a.model}/openvino_ngram_embeddings_model.xml", "CPU")
    t0 = time.time()
    lm = core.compile_model(f"{a.model}/openvino_language_model.xml", "GPU")
    req = lm.create_infer_request()
    print(f"nạp {time.time() - t0:.0f}s", flush=True)
    ref = np.load(a.ref) if a.ref else None
    out, res = {}, []
    for name, texts in sets.items():
        nll = n = agree = 0
        for j, s in enumerate(texts):
            ids = np.array(tok.encode(s, add_special_tokens=False).input_ids.data[0][:a.seq], dtype=np.int64)[None]
            T = ids.shape[1]
            req.reset_state()
            lg = req.infer({"inputs_embeds": emb({"input": ids})["inputs_embeds"],
                            "attention_mask": np.ones((1, T), np.int64),
                            "position_ids": np.broadcast_to(np.arange(T, dtype=np.int64), (4, 1, T)).copy(),
                            "ngram_embeddings": ngr({"input_ids": ids, "ngram_history": np.full((1, 2), EOS, np.int64)})["ngram_embeddings"],
                            "beam_idx": np.zeros(1, np.int32)})["logits"][0, :-1].astype(np.float64)
            assert lg.shape[0] == T - 1, f"logits chỉ có {lg.shape} (model cắt bớt vị trí?)"
            lg -= lg.max(-1, keepdims=True)
            lp = lg - np.log(np.exp(lg).sum(-1, keepdims=True))
            nll -= lp[np.arange(T - 1), ids[0, 1:]].sum()
            n += T - 1
            top = lg.argmax(-1).astype(np.int32)
            out[f"{name}{j}"] = top
            if ref is not None:
                agree += int((top == ref[f"{name}{j}"]).sum())
        res.append(f"{name}: PPL {math.exp(nll / n):.4f}" + (f", trùng top-1 với gốc {agree / n * 100:.2f}%" if ref is not None else "") + f" ({n} token)")
    os.makedirs(os.path.join(ROOT, "work", "calib"), exist_ok=True)
    np.savez(os.path.join(ROOT, "work", "calib", os.path.basename(a.model.rstrip("/")) + "_top1.npz"), **out)  # để --ref lần sau
    print(f"{os.path.basename(a.model.rstrip('/'))}: " + " | ".join(res) + f" ({time.time() - t0:.0f}s)", flush=True)


if __name__ == "__main__":
    main()
