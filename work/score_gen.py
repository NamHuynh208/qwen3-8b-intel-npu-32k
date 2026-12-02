r"""Chấm câu trả lời sinh trên NPU bằng model bf16 gốc (CPU): token nào bf16 cho xác suất rất thấp = nghi lỗi chữ
(vd "xung đốc" thay "xung đột", rơi chữ). Dùng: .venv\Scripts\python work\score_gen.py <records.json> [--ref work/qwen3-8b-abl19]
records.json = [{"cfg": tên cấu hình, "q": câu hỏi, "system": ..., "text": câu trả lời}, ...]
In theo cấu hình: lỗi/1000 token (p<1%), NLL trung bình, và vài lỗi kèm ngữ cảnh."""
import argparse
import collections
import json
import os
import re

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
REP_RE = re.compile(r"\b(\w+)(?:[ ,]+\1\b){2,}", re.I)  # 1 chữ lặp 3 lần liền; cụm 2 chữ ("bao la, bao la") bắt bằng dòng lặp


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("records")
    ap.add_argument("--ref", default=os.path.join(ROOT, "work", "qwen3-8b-abl19"))
    ap.add_argument("--thr", type=float, default=0.01)
    ap.add_argument("--show", type=int, default=6)
    a = ap.parse_args()
    torch.set_num_threads(os.cpu_count())
    tok = AutoTokenizer.from_pretrained(a.ref)
    m = AutoModelForCausalLM.from_pretrained(a.ref, dtype=torch.bfloat16).eval()
    recs = json.load(open(a.records, encoding="utf-8"))
    agg = collections.defaultdict(lambda: {"n": 0, "bad": 0, "rep": 0, "nll": 0.0, "ex": []})
    for r in recs:
        msgs = ([{"role": "system", "content": r["system"]}] if r.get("system") else []) + [{"role": "user", "content": r["q"]}]
        pre = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False)
        p_ids = tok(pre, add_special_tokens=False).input_ids
        a_ids = tok(r["text"], add_special_tokens=False).input_ids
        ids = torch.tensor([p_ids + a_ids])
        with torch.inference_mode():
            lp = torch.log_softmax(m(ids).logits[0, len(p_ids) - 1:-1].float(), -1)
        tlp = lp[torch.arange(len(a_ids)), torch.tensor(a_ids)]
        s = agg[r["cfg"]]
        s["n"] += len(a_ids)
        s["nll"] -= tlp.sum().item()
        for i in (tlp < torch.log(torch.tensor(a.thr))).nonzero().flatten().tolist():
            s["bad"] += 1
            if len(s["ex"]) < a.show:
                best = tok.decode([lp[i].argmax().item()])
                s["ex"].append(f"…{tok.decode(a_ids[max(0, i - 6):i])}[{tok.decode([a_ids[i]])}→{best}]{tok.decode(a_ids[i + 1:i + 3])}…")
        # lặp: cùng 1 chữ 3 lần liền ("mò mò mò") hoặc 1 dòng xuất hiện >= 3 lần
        lines = [x.strip() for x in r["text"].split("\n") if len(x.strip()) > 3]
        s["rep"] += len(REP_RE.findall(r["text"])) + sum(c - 2 for c in collections.Counter(lines).values() if c >= 3)
    for name, s in agg.items():
        print(f"{name}: {1000 * s['bad'] / s['n']:.1f} lỗi/1000 tok, lặp {s['rep']}, NLL {s['nll'] / s['n']:.3f}, {s['n']} tok", flush=True)
        for e in s["ex"]:
            print("    " + e.replace("\n", "⏎"))


if __name__ == "__main__":
    main()
