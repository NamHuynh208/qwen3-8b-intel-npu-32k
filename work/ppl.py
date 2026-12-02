r"""Đo perplexity (càng thấp càng tốt) trên văn bản giữ riêng: wiki tiếng Việt + wikitext tiếng Anh.
Dùng: .venv\Scripts\python work\ppl.py <model_dir> [--hf] [--k 40] [--seq 512]
OpenVINO IR chạy trên CPU (số liệu chất lượng nén giống NPU); --hf = model HF gốc chạy torch làm mốc.
"""
import argparse
import json
import math
import os
import time

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("model")
    ap.add_argument("--hf", action="store_true")
    ap.add_argument("--k", type=int, default=40)
    ap.add_argument("--seq", type=int, default=512)
    a = ap.parse_args()
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(a.model)
    t = json.load(open(os.path.join(ROOT, "work", "texts.json"), encoding="utf-8"))
    sets = {"vi": t["vi"][-a.k:], "en": t["en_test"][:a.k]}  # vi[-k:] không trùng dữ liệu mẫu lúc nén
    t0 = time.time()
    if a.hf:
        import torch
        from transformers import AutoModelForCausalLM
        torch.set_num_threads(os.cpu_count())
        m = AutoModelForCausalLM.from_pretrained(a.model, dtype=torch.bfloat16).eval()

        def logits(ids):
            with torch.inference_mode():
                return m(torch.tensor([ids])).logits[0].float().numpy()
    else:
        from optimum.intel import OVModelForCausalLM
        m = OVModelForCausalLM.from_pretrained(a.model, device="CPU",
                                               ov_config={"INFERENCE_PRECISION_HINT": "f32"})

        def logits(ids):
            import torch
            return m(input_ids=torch.tensor([ids]), attention_mask=torch.ones(1, len(ids), dtype=torch.long)).logits[0].float().numpy()
    res = {}
    for name, texts in sets.items():
        nll, n = 0.0, 0
        for s in texts:
            ids = tok(s).input_ids[:a.seq]
            lg = logits(ids)[:-1].astype(np.float64)
            lg -= lg.max(-1, keepdims=True)
            lp = lg - np.log(np.exp(lg).sum(-1, keepdims=True))
            nll -= lp[np.arange(len(ids) - 1), ids[1:]].sum()
            n += len(ids) - 1
        res[name] = math.exp(nll / n)
    print(f"PPL {os.path.basename(a.model.rstrip('/'))}: vi {res['vi']:.4f}  en {res['en']:.4f}  ({time.time() - t0:.0f}s)", flush=True)


if __name__ == "__main__":
    main()
