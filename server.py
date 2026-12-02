r"""Server OpenAI-compatible (chat/completions + tool calling + stream từng token) cho Qwen3-8B trên NPU, dùng cho opencode.
Dùng: .venv\Scripts\python server.py [port] [số worker]   → http://127.0.0.1:8765/v1"""
import json
import os
import queue
import re
import sys
import time
import uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import openvino_genai as g

sys.stdout.reconfigure(encoding="utf-8")
PORT = int(sys.argv[1]) if len(sys.argv) > 1 else 8765
WORKERS = int(sys.argv[2]) if len(sys.argv) > 2 else 1
MODEL = "qwen3-8b"
# Bản tự làm: abliterate (lớp 19) + INT4 sym group 128 + 20% lớp nhạy nhất INT8 sym, AWQ+SE (work/export_ov.py --ratio 0.8).
# Lỗi chữ tiếng Việt (work/score_gen.py, bf16 chấm): r80 0.3/1000 tok, g128 2.9, per-channel 7.9, Intel gốc 26.2.
# Tốc độ NPU (prompt ngắn): r80 13.8 tok/s, models/qwen3-8b-npu-abl-g128 16.7, models/qwen3-8b-npu-abl 18.5.
MODEL_DIR = os.environ.get("QWEN_MODEL", "models/qwen3-8b-npu-abl-g128-r80")
# 32K (31744 + 1024) là mức lớn nhất vừa RAM 32GB: 16K ~9.7GB/worker; 40K (max Qwen3-8B) >20GB → OUT_OF_HOST_MEMORY.
MAX_PROMPT = 31744
# Giữ y hệt chat.py để dùng chung blob trong .npucache. PARALLEL_COMPILE: compile lần đầu nhanh ~1.6x (đo ở 4K).
NPU_CFG = {"MAX_PROMPT_LEN": MAX_PROMPT, "MIN_RESPONSE_LEN": 1024, "CACHE_DIR": ".npucache",
           "NPUW_PARALLEL_COMPILE": "YES", "COMPILATION_NUM_THREADS": 16,
           # opencode gửi lại cả hội thoại mỗi bước: cache KV phần đầu giống nhau → bước sau chờ chữ đầu 12s→1.5-3s (đo 6K). Khối 512 tốt nhất (256 lượt đầu chậm, 2048 lỗi).
           "NPUW_LLM_ENABLE_PREFIX_CACHING": "YES", "NPUW_LLM_PREFILL_CHUNK_SIZE": 512}
POOL = queue.Queue()
THINK_RE = re.compile(r"<think>.*?</think>", re.S)
TOOL_RE = re.compile(r"<tool_call>\s*(.*?)\s*</tool_call>", re.S)
TAGS = ("<think>", "<tool_call>")
# Chỉ cho Qwen: bỏ skill/subagent/code-mode/ảnh, giữ tool sửa code cơ bản.
KEEP_TOOLS = {"read", "write", "edit", "glob", "grep", "shell", "bash", "list"}
# Phần system opencode chèn thêm sau prompt của agent: Code Mode (MCP), AGENTS.md/CLAUDE.md, prompt plugin (Ponytail...).
SYSTEM_CUT_RE = re.compile(r"\n(# Code Mode|Instructions from:|<env>)")
ENV_RE = re.compile(r"<env>.*?</env>", re.S)


def text_of(content):
    if isinstance(content, list):  # [{"type": "text", "text": ...}, ...]
        return "".join(p.get("text", "") for p in content if isinstance(p, dict))
    return content or ""


def slim_system(s):
    """Giữ prompt của agent + khối <env> (thư mục làm việc, OS); bỏ skill, md, plugin."""
    env = ENV_RE.search(s)
    return SYSTEM_CUT_RE.split(s, 1)[0].strip() + ("\n\n" + env.group(0) if env else "")


def build_history(body):
    msgs = []
    for m in body.get("messages", []):
        m = {**m, "content": text_of(m.get("content"))}
        if m["role"] == "developer":
            m["role"] = "system"
        if m["role"] == "system":
            m["content"] = slim_system(m["content"])
        msgs.append(m)
    h = g.ChatHistory(msgs)
    tools = [t for t in body.get("tools") or [] if t.get("function", {}).get("name") in KEEP_TOOLS]
    if tools:
        h.set_tools(tools)
    # Tắt thinking mặc định: NPU chậm, thinking tốn hàng trăm token mỗi bước agent. Bật khi client gửi reasoning_effort
    # hoặc câu hỏi cuối có "/think" (opencode chưa gửi reasoning_effort cho model này). Đo: 9.9 vs 9.11 không thinking
    # sai 13/13 lần, thinking đúng 4/4 (300-565 token, 27-49s).
    last = next((m["content"] for m in reversed(msgs) if m["role"] == "user"), "")
    h.set_extra_context({"enable_thinking": bool(body.get("reasoning_effort")) or "/think" in last})
    return h, len(tools)


def visible(text):
    """Phần chữ hiện được ngay khi đang sinh: bỏ <think>, dừng ở <tool_call>, giữ lại tag đang viết dở."""
    t = THINK_RE.sub("", text)
    for tag in TAGS:
        if (i := t.find(tag)) >= 0:
            t = t[:i]
    for tag in TAGS:
        for k in range(len(tag) - 1, 0, -1):
            if t.endswith(tag[:k]):
                t = t[:-k]
                break
    return t.lstrip()


def parse(text):
    text = THINK_RE.sub("", text).strip()
    calls = []
    for raw in TOOL_RE.findall(text):
        try:
            j = json.loads(raw)
        except json.JSONDecodeError:
            continue
        args = j.get("arguments", {})
        calls.append({"id": "call_" + uuid.uuid4().hex[:12], "type": "function",
                      "function": {"name": j.get("name", ""),
                                   "arguments": args if isinstance(args, str) else json.dumps(args, ensure_ascii=False)}})
    return TOOL_RE.sub("", text).strip(), calls


def complete(body, on_delta=None):
    """Sinh trả lời; on_delta(str) nhận từng đoạn chữ mới (trả True để dừng, vd client ngắt)."""
    h, n_tools = build_history(body)
    pipe = POOL.get()  # hết worker rảnh thì request chờ ở đây
    try:
        tok = pipe.get_tokenizer()
        prompt = tok.apply_chat_template(h, add_generation_prompt=True, tools=h.get_tools(), extra_context=h.get_extra_context())
        n_in = tok.encode(prompt, add_special_tokens=False).input_ids.get_size()
        print(f"[req] {len(body.get('messages', []))} msg, {n_tools} tools, prompt {n_in} tok, rảnh {POOL.qsize()}/{WORKERS}", flush=True)
        if n_in > MAX_PROMPT:
            raise ValueError(f"prompt {n_in} token vượt MAX_PROMPT_LEN {MAX_PROMPT}")
        # Giữ sampling của generation_config.json (Qwen3 không nên greedy); chỉ nhận max_tokens từ client.
        cfg = pipe.get_generation_config()
        cfg.max_new_tokens = min(int(body.get("max_tokens") or body.get("max_completion_tokens") or 1024), 1024)
        # Không dùng presence_penalty: tiếng Việt lặp âm tiết nhiều, phạt 1.5 làm lỗi chữ x2 ("xung đốc", "ấn nhất");
        # đo work/score_gen.py: t0.6/p0.95 mặc định 7.9 lỗi/1000 tok, pp0.5 11.1, pp1.5 16.2, rp1.05 10.1, t0.5 10.0.
        if body.get("presence_penalty"):
            cfg.presence_penalty = float(body["presence_penalty"])
        cfg.apply_chat_template = False  # prompt đã áp template ở trên (cần nó để đếm token)
        buf, sent, first = [], [""], []

        def stream(piece):
            first or first.append(time.time())
            buf.append(piece)
            if on_delta:
                v = visible("".join(buf))
                if len(v) > len(sent[0]) and v.startswith(sent[0]):
                    stop = on_delta(v[len(sent[0]):])
                    sent[0] = v
                    return bool(stop)
            return False

        t = time.time()
        out = str(pipe.generate(prompt, cfg, streamer=stream))  # input str → trả về str
        n_out = tok.encode(out, add_special_tokens=False).input_ids.get_size()
    finally:
        POOL.put(pipe)
    content, calls = parse(out)
    if on_delta and content.startswith(sent[0]) and len(content) > len(sent[0]):
        on_delta(content[len(sent[0]):])  # phần còn giữ lại cuối cùng
    dt = time.time() - t
    ttft = (first[0] if first else time.time()) - t  # chờ chữ đầu = xử lý prompt (phần mới so với lượt trước)
    print(f"[res] {n_out} tok: chờ chữ đầu {ttft:.1f}s + sinh {n_out / max(dt - ttft, 1e-6):.1f} tok/s = {dt:.1f}s, {len(calls)} tool call", flush=True)
    return content, calls, {"prompt_tokens": n_in, "completion_tokens": n_out, "total_tokens": n_in + n_out}


class Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def send_json(self, code, obj):
        data = json.dumps(obj, ensure_ascii=False).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self):
        if self.path.rstrip("/").endswith("/models"):
            return self.send_json(200, {"object": "list", "data": [{"id": MODEL, "object": "model", "owned_by": "local"}]})
        self.send_json(404, {"error": {"message": "not found"}})

    def do_POST(self):
        if not self.path.rstrip("/").endswith("/chat/completions"):
            return self.send_json(404, {"error": {"message": "not found"}})
        try:
            body = json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0))))
        except ValueError as e:
            return self.send_json(400, {"error": {"message": str(e), "type": "invalid_request_error"}})
        json.dump(body, open("last_request.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)  # để xem opencode gửi gì
        cid, now = "chatcmpl-" + uuid.uuid4().hex[:12], int(time.time())
        base = {"id": cid, "object": "chat.completion.chunk", "created": now, "model": MODEL}
        stream = bool(body.get("stream"))
        started = []

        def sse(obj):
            self.wfile.write(f"data: {json.dumps(obj, ensure_ascii=False)}\n\n".encode())
            self.wfile.flush()

        def on_delta(text):
            try:
                if not started:  # gửi header SSE khi có chữ đầu tiên, để lỗi trước đó vẫn trả được JSON
                    self.send_response(200)
                    self.send_header("Content-Type", "text/event-stream")
                    self.send_header("Cache-Control", "no-cache")
                    self.send_header("Connection", "close")
                    self.end_headers()
                    started.append(1)
                    sse({**base, "choices": [{"index": 0, "delta": {"role": "assistant", "content": ""}, "finish_reason": None}]})
                sse({**base, "choices": [{"index": 0, "delta": {"content": text}, "finish_reason": None}]})
            except OSError:
                return True  # client đã ngắt → dừng sinh, trả worker cho request khác
            return False

        try:
            content, calls, usage = complete(body, on_delta if stream else None)
        except ValueError as e:
            code = "context_length_exceeded" if "MAX_PROMPT_LEN" in str(e) else "invalid_request"
            return self.send_json(400, {"error": {"message": str(e), "type": "invalid_request_error", "code": code}})
        except Exception as e:
            print(f"[err] {e}", flush=True)
            if started:
                self.close_connection = True
                return
            return self.send_json(500, {"error": {"message": str(e)}})
        finish = "tool_calls" if calls else "stop"
        if not stream:
            msg = {"role": "assistant", "content": content or None, **({"tool_calls": calls} if calls else {})}
            return self.send_json(200, {"id": cid, "object": "chat.completion", "created": now, "model": MODEL,
                                        "choices": [{"index": 0, "message": msg, "finish_reason": finish}], "usage": usage})
        try:
            if not started:
                on_delta("")
            for i, c in enumerate(calls):
                sse({**base, "choices": [{"index": 0, "delta": {"tool_calls": [{"index": i, **c}]}, "finish_reason": None}]})
            sse({**base, "choices": [{"index": 0, "delta": {}, "finish_reason": finish}]})
            if (body.get("stream_options") or {}).get("include_usage"):
                sse({**base, "choices": [], "usage": usage})
            self.wfile.write(b"data: [DONE]\n\n")
            self.wfile.flush()
        except OSError:
            pass
        self.close_connection = True

    def log_message(self, *a):
        pass


if __name__ == "__main__":
    for i in range(WORKERS):
        try:  # mỗi worker 32K ~16GB RAM; thiếu RAM thì chạy với số worker đã nạp được
            POOL.put(g.LLMPipeline(MODEL_DIR, "NPU", **NPU_CFG))
        except RuntimeError as e:
            if i == 0:
                raise
            print(f"Không nạp được worker {i + 1} (thiếu RAM?): {str(e).splitlines()[-1][:150]}", flush=True)
            WORKERS = i
            break
    print(f"NPU server sẵn sàng: http://127.0.0.1:{PORT}/v1  (model id: {MODEL}, {WORKERS} worker)", flush=True)
    ThreadingHTTPServer(("127.0.0.1", PORT), Handler).serve_forever()
