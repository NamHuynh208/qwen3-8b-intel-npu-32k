"""Thêm văn bản kiến thức chung (wiki vi + en trong work/texts.json) vào bộ đếm expert: chỉ đếm trên code/chat thì cắt mất
expert lo kiến thức bách khoa (PPL wiki tăng 19% dù chỉ bỏ 0.6% lượt REAP). Không lấy vi[-40:]/en_test — dùng để đo (ppl_ov4.py).
Ra: work/calib/calib_wiki.jsonl → calib_prep.py 4096 calib_wiki.jsonl. Dùng: python work/calib_wiki.py [ký_tự_mỗi_thứ_tiếng=600000]"""
import json
import os
import sys

DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "calib")
BUDGET = int(sys.argv[1]) if len(sys.argv) > 1 else 600_000
CHUNK = 12_000

if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    t = json.load(open(os.path.join(os.path.dirname(DIR), "texts.json"), encoding="utf-8"))
    out = []
    for name, texts in (("vi", t["vi"][:-40]), ("en", t["en_train"])):
        n = 0
        for s in texts:  # mỗi bài lấy tối đa 1 đoạn để nhiều chủ đề nhất
            if n >= BUDGET:
                break
            out.append({"project": f"wiki_{name}", "text": s[:CHUNK]})
            n += len(out[-1]["text"])
        print(f"{name}: {n} ký tự")
    with open(os.path.join(DIR, "calib_wiki.jsonl"), "w", encoding="utf-8") as f:
        for r in out:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"{len(out)} đoạn → {DIR}/calib_wiki.jsonl")
