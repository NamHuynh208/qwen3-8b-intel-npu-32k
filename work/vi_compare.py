"""Gửi 8 câu hỏi tiếng Việt (giống foreign_bench) tới server OpenAI-compatible, lưu câu trả lời để so 2 model bằng mắt
+ đếm chữ Nga/Trung/Hàn lọt vào. Dùng: python work/vi_compare.py <base_url> <tên_kết_quả>  → work/vi_<tên>.json"""
import json
import pathlib
import sys
import time
import urllib.request

import ast

from foreign_tokens import FOREIGN

# foreign_bench.py chạy vòng đo ngay khi import → chỉ đọc hằng PROMPTS từ mã nguồn
PROMPTS = next(ast.literal_eval(n.value) for n in ast.parse(pathlib.Path(__file__).with_name("foreign_bench.py").read_text(encoding="utf-8")).body
               if isinstance(n, ast.Assign) and getattr(n.targets[0], "id", "") == "PROMPTS")

if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    base, name = sys.argv[1], sys.argv[2]
    res = []
    for p in PROMPTS:
        t = time.time()
        body = {"model": "x", "messages": [{"role": "user", "content": p}], "max_tokens": 700}
        req = urllib.request.Request(f"{base}/chat/completions", json.dumps(body).encode(), {"Content-Type": "application/json"})
        r = json.load(urllib.request.urlopen(req, timeout=900))
        text = r["choices"][0]["message"].get("content") or ""
        res.append({"prompt": p, "answer": text, "foreign": FOREIGN.findall(text), "s": round(time.time() - t, 1)})
        print(f"{len(text)} ký tự, {len(res[-1]['foreign'])} chữ lạ, {res[-1]['s']}s", flush=True)
    pathlib.Path(__file__).with_name(f"vi_{name}.json").write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")
