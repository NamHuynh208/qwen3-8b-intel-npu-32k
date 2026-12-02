r"""Cho 1 model trả lời bộ câu hỏi tiếng Việt cố định trên NPU, lưu câu trả lời + tốc độ để so sánh.
Dùng: .venv\Scripts\python work\compare.py <model_dir> <out.json> [--device NPU] [--max_prompt 4096]
"""
import argparse
import json
import re
import time

import openvino_genai as g

QS = [
    "Giải thích cho học sinh lớp 8 vì sao có ngày và đêm, ngắn gọn.",
    "Viết một đoạn văn khoảng 120 từ tả cảnh Hà Nội vào mùa thu.",
    "Viết hàm Python kiểm tra một số có phải số nguyên tố không, giải thích từng dòng bằng tiếng Việt.",
    "Một cửa hàng giảm giá 20% rồi giảm tiếp 10% trên giá đã giảm. Tổng cộng giảm bao nhiêu phần trăm? Giải thích.",
    "Thành ngữ 'nước đổ đầu vịt' nghĩa là gì? Cho một ví dụ.",
    "Dịch sang tiếng Việt tự nhiên: 'The meeting has been pushed back to next Thursday due to scheduling conflicts.'",
    "So sánh ngắn gọn ưu nhược điểm của làm việc tại nhà và làm việc ở văn phòng.",
    "Tôi bị lỗi 'ModuleNotFoundError: No module named requests' khi chạy Python, sửa thế nào?",
]


def final_text(s):
    """gpt-oss (harmony): bỏ kênh analysis, giữ kênh final. Qwen: bỏ <think>."""
    if "<|channel|>final<|message|>" in s:
        s = s.split("<|channel|>final<|message|>", 1)[1]
    elif "final<|message|>" in s:
        s = s.split("final<|message|>", 1)[1]
    elif s.startswith("analysis") and "assistantfinal" in s:  # token đặc biệt đã bị bỏ khi decode
        s = s.split("assistantfinal", 1)[1]
    s = re.sub(r"<think>.*?</think>", "", s, flags=re.S)
    return re.sub(r"<\|[a-z_]+\|>", "", s).strip()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("model")
    ap.add_argument("out")
    ap.add_argument("--device", default="NPU")
    ap.add_argument("--max_prompt", type=int, default=4096)
    ap.add_argument("--max_new", type=int, default=1024)
    ap.add_argument("--n", type=int, default=len(QS))
    a = ap.parse_args()
    t = time.time()
    kw = {"MAX_PROMPT_LEN": a.max_prompt, "MIN_RESPONSE_LEN": a.max_new, "CACHE_DIR": ".npucache"} if a.device == "NPU" else {}
    p = g.LLMPipeline(a.model, a.device, **kw)
    load = time.time() - t
    print(f"nạp {load:.0f}s", flush=True)
    tok = p.get_tokenizer()
    cfg = p.get_generation_config()
    cfg.max_new_tokens = a.max_new
    gptoss = "<|channel|>" in tok.chat_template
    res = {"model": a.model, "load_s": load, "answers": []}
    for q in QS[:a.n]:
        h = g.ChatHistory([{"role": "user", "content": q}])
        h.set_extra_context({"enable_thinking": False} if not gptoss else {"reasoning_effort": "low"})
        r = p.generate(h, cfg)
        m = r.perf_metrics
        raw = r.texts[0]
        ans = final_text(raw)
        item = {"q": q, "a": ans, "ttft_s": m.get_ttft().mean / 1000, "tok_s": m.get_throughput().mean,
                "n_tok": m.get_num_generated_tokens(), "raw_len": len(raw)}
        res["answers"].append(item)
        print(f"--- {q}\n{ans[:400]}\n[{item['n_tok']} tok, {item['tok_s']:.1f} tok/s, chữ đầu {item['ttft_s']:.1f}s]", flush=True)
    json.dump(res, open(a.out, "w", encoding="utf-8"), ensure_ascii=False, indent=1)


if __name__ == "__main__":
    main()
