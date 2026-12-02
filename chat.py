r"""Chat với LLM local trên NPU. Dùng: .venv\Scripts\python chat.py [model_dir] [device]
Gõ '/think câu hỏi' để model suy nghĩ kỹ (chậm hơn) cho câu đó; mặc định tắt thinking như server.py.
Mặc định 8B 32K sampling (~13.8 tok/s)."""
import os
import sys
import time

import openvino_genai as ov_genai

device = sys.argv[2] if len(sys.argv) > 2 else "NPU"
# NPU cần bản -npu (INT4 sym); CPU/GPU dùng bản gốc.
model_dir = sys.argv[1] if len(sys.argv) > 1 else (os.environ.get("QWEN_MODEL", "models/qwen3-8b-npu-abl-g128-r80") if device == "NPU" else "models/qwen3-8b")  # giống server.py
# NPU 32K context (31744 + 1024; lịch sử chat tính vào prompt). 40K (max Qwen3-8B) hết RAM 32GB khi chạy.
# Đã bỏ draft 0.6B: với r80 draft còn 9.8-12 tok/s < 13.8 không draft, và NPU speculative bắt buộc greedy (hay lặp câu).
NPU_CFG = {"MAX_PROMPT_LEN": 31744, "MIN_RESPONSE_LEN": 1024, "CACHE_DIR": ".npucache",
           "NPUW_PARALLEL_COMPILE": "YES", "COMPILATION_NUM_THREADS": 16,
           "NPUW_LLM_ENABLE_PREFIX_CACHING": "YES", "NPUW_LLM_PREFILL_CHUNK_SIZE": 512}  # giống server.py để chung blob
# Model đôi khi tự bịa lượt người dùng hoặc lặp mãi 1 dòng → streamer tự dừng.
FAKE_TURN = ("\nHuman:", "\nUser:")


def looping(text):
    """True nếu 3 dòng hoàn chỉnh cuối giống hệt nhau (kiểu '(Đáp án: X)' lặp mãi)."""
    lines = [s.strip() for s in text.split("\n")[:-1] if s.strip()]
    return len(lines) >= 3 and lines[-1] == lines[-2] == lines[-3]


def unloop(text):
    """Bỏ các dòng lặp liên tiếp ở cuối, giữ 1 dòng."""
    out, last = [], None
    for s in text.rstrip().split("\n"):
        if s.strip():
            if s.strip() == last:
                continue
            last = s.strip()
        out.append(s)
    return "\n".join(out).rstrip()


t = time.time()
pipe = ov_genai.LLMPipeline(model_dir, device, **NPU_CFG) if device == "NPU" else ov_genai.LLMPipeline(model_dir, device)
print(f"Đã nạp {model_dir} lên {device} trong {time.time() - t:.0f}s.", flush=True)
print("Gõ 'exit' để thoát.\n")
tok = pipe.get_tokenizer()
history = ov_genai.ChatHistory()
while True:
    try:
        q = input("Bạn: ").strip()
    except (EOFError, KeyboardInterrupt):
        break
    if q.lower() in ("exit", "quit"):
        break
    think = q.startswith("/think")
    q = q.removeprefix("/think").strip()
    if not q:
        continue
    history.append({"role": "user", "content": q})
    history.set_extra_context({"enable_thinking": think})
    cfg = pipe.get_generation_config()
    cfg.max_new_tokens = 1024
    # sampling theo generation_config.json (temp 0.6, top_p 0.95, top_k 20), ít lỗi chữ nhất (xem server.py).
    print("AI: ", end="", flush=True)
    first, buf, stopped = [], [], []

    def stream(s):
        first or first.append(time.time())
        buf.append(s)
        print(s, end="", flush=True)
        if any(x in "".join(buf[-8:]) for x in FAKE_TURN):
            stopped.append("fake")
        elif "\n" in s and looping("".join(buf)):
            stopped.append("loop")
        return bool(stopped)

    t = time.time()
    try:
        r = pipe.generate(history, cfg, streamer=stream)
    except RuntimeError as e:
        if "MAX_PROMPT_LEN" not in str(e):
            raise
        # Lịch sử vượt giới hạn NPU 32K → bắt đầu hội thoại mới rồi hỏi lại.
        print("(lịch sử chat đã đầy, bắt đầu hội thoại mới)\nAI: ", end="", flush=True)
        history = ov_genai.ChatHistory([{"role": "user", "content": q}])
        history.set_extra_context({"enable_thinking": think})
        first.clear(), buf.clear(), stopped.clear()
        t = time.time()
        r = pipe.generate(history, cfg, streamer=stream)
    text = r.texts[0] if hasattr(r, "texts") else str(r)
    n = tok.encode(text).input_ids.get_size()
    if stopped and stopped[0] == "fake":
        for x in FAKE_TURN:
            text = text.split(x)[0]
        text = text.rstrip()
    elif stopped:  # bỏ dòng dở sau lần xuống dòng cuối rồi bỏ dòng lặp
        text = unloop(text.rsplit("\n", 1)[0])
        print("\n(đã dừng vì lặp)", end="")
    history.append({"role": "assistant", "content": text})
    gen = time.time() - (first[0] if first else t)
    print(f"\n[{n / max(gen, 1e-6):.1f} tok/s, token đầu {(first[0] if first else time.time()) - t:.1f}s]\n")
