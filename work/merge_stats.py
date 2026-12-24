"""Cộng expert_stats.json của nhiều lần chạy Kaggle (count/wsum/reap đều là tổng theo token → cộng được).
Dùng: python work/merge_stats.py <ra.json> <vào1.json> <vào2.json> ..."""
import json
import sys

import numpy as np

if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    out, ins = sys.argv[1], [json.load(open(p)) for p in sys.argv[2:]]
    layers = {}
    for d in ins:
        assert len(d["layers"]) == 40, f"thiếu lớp: {len(d['layers'])}"
        for L, v in d["layers"].items():
            acc = layers.setdefault(L, {k: np.zeros(256) for k in v})
            for k in v:
                acc[k] += np.array(v[k])
    json.dump({"repo": ins[0]["repo"], "tokens": sum(d["tokens"] for d in ins), "sources": sys.argv[2:],
               "layers": {L: {k: a.tolist() for k, a in v.items()} for L, v in layers.items()}}, open(out, "w"))
    print(f"{len(ins)} tệp, {sum(d['tokens'] for d in ins)} token → {out}")
