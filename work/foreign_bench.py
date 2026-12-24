"""Đếm chữ Nga/Trung/Hàn lọt vào câu trả lời tiếng Việt của Qwen4 (llama-server :8767) theo từng cách lấy mẫu.
Dùng: .venv/Scripts/python work/foreign_bench.py [cấu_hình...]   (base t07 ban ban_t07)"""
import json
import sys
import time
import urllib.request

from foreign_tokens import FOREIGN

BAN = [[i, False] for i in json.load(open("work/foreign_tokens.json"))]
CONFIGS = {"base": {}, "t07": {"temperature": 0.7, "top_p": 0.8},
           "ban": {"logit_bias": BAN}, "ban_t07": {"temperature": 0.7, "top_p": 0.8, "logit_bias": BAN}}
PROMPTS = ["Giải thích chi tiết cách hoạt động của bộ nhớ đệm (cache) CPU L1/L2/L3 cho người mới.",
           "Viết hàm Python đọc file CSV lớn theo từng khối, có chú thích tiếng Việt, rồi giải thích từng bước.",
           "So sánh ưu nhược điểm của SQLite và PostgreSQL cho một ứng dụng nhỏ, trả lời bằng tiếng Việt.",
           "Tại sao proxy HTTP cần dùng chunked transfer encoding khi chuyển tiếp stream SSE? Giải thích kỹ.",
           "Hướng dẫn debug lỗi memory leak trong một ứng dụng Node.js, nêu công cụ và các bước cụ thể.",
           "Kể tóm tắt lịch sử phát triển của trí tuệ nhân tạo từ 1950 đến nay.",
           "Viết đoạn TypeScript gọi API có retry và timeout, chú thích bằng tiếng Việt, rồi giải thích.",
           "Giải thích khái niệm Mixture of Experts trong mô hình ngôn ngữ lớn bằng ví dụ dễ hiểu."]


def chat(prompt, extra):
    body = {"messages": [{"role": "user", "content": prompt}], "max_tokens": 600, **extra}
    req = urllib.request.Request("http://127.0.0.1:8767/v1/chat/completions", json.dumps(body).encode(), {"Content-Type": "application/json"})
    return json.load(urllib.request.urlopen(req, timeout=900))


for name in sys.argv[1:] or CONFIGS:
    bad, toks, tps, samples = 0, 0, [], []
    for p in PROMPTS:
        r = chat(p, CONFIGS[name])
        m = r["choices"][0]["message"]
        text = (m.get("reasoning_content") or "") + (m.get("content") or "")
        hits = FOREIGN.findall(text)
        bad += len(hits); toks += r["usage"]["completion_tokens"]; tps.append(r["timings"]["predicted_per_second"])
        for h in hits[:2]:
            i = text.index(h); samples.append(text[max(0, i - 15):i + 10].replace("\n", " "))
    print(f"{name}: {bad} ký tự lạ / {toks} token, {sum(tps) / len(tps):.1f} tok/s, ví dụ: {samples[:4]}", flush=True)
