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

from prompt_filter import keep_tools, slim_system, text_of

sys.stdout.reconfigure(encoding="utf-8")
PORT = int(sys.argv[1]) if len(sys.argv) > 1 else 8765
WORKERS = int(sys.argv[2]) if len(sys.argv) > 2 else 1
# QWEN_DEVICE=GPU: model VLM trên GPU Arc qua VLMPipeline, MTP nếu model có draft sẵn (mặc định Qwen4-35B-A3B).
GPU = os.environ.get("QWEN_DEVICE", "NPU").upper() == "GPU"
# QWEN_MTP=0: bỏ MTP để bật prefix caching (agent gửi lại cả hội thoại; MTP bắt prefill lại 15K token mỗi bước = 50-78s).
MTP = GPU and os.environ.get("QWEN_MTP", "1") != "0"
# Qwen3.8 nghĩ ngắn (reasoning_effort low) trước khi trả lời: bắt lỗi kiểu đặt biến trùng tên hàm (thử task backend thật). QWEN_THINK=off để tắt.
THINK = os.environ.get("QWEN_THINK", "low") if GPU else "off"
# Bản tự làm: abliterate (lớp 19) + INT4 sym group 128 + 20% lớp nhạy nhất INT8 sym, AWQ+SE (work/export_ov.py --ratio 0.8).
# Lỗi chữ tiếng Việt (work/score_gen.py, bf16 chấm): r80 0.3/1000 tok, g128 2.9, per-channel 7.9, Intel gốc 26.2.
# Tốc độ NPU (prompt ngắn): r80 13.8 tok/s, models/qwen3-8b-npu-abl-g128 16.7, models/qwen3-8b-npu-abl 18.5.
MODEL_DIR = os.environ.get("QWEN_MODEL", "models/qwen4-35b-a3b-ov" if GPU else "models/qwen3-8b-npu-abl-g128-r80")
# QWEN_MODEL=models/qwen4-35b-a3b-ov (OpenVINO nightly, .venv-ovnightly): MoE 3B active, GPU 29 tok/s, MTP 2 → 31-36 (đo 2026-12-07).
QWEN4 = "qwen4" in MODEL_DIR.lower()
MODEL = "qwen4-35b-a3b" if QWEN4 else os.path.basename(MODEL_DIR.rstrip("/\\")) if GPU else "qwen3-8b"
EFFORTS = ("low", "high", "xhigh") if QWEN4 else ("low", "medium", "xhigh")  # mức template từng model nhận
# Qwen4: KHÔNG dùng CACHE_DIR (lần đầu xuất blob 18GB giữ thêm 1 bản trong RAM → RAM trống 1.2GB); KV cố định 2GB ≈ đủ 64K
# (KV chỉ ở 10/40 lớp) và giữ RAM trống ≥1.6GB khi có MTP.
GPU_CACHE = {} if QWEN4 else {"CACHE_DIR": ".gpucache"}
KV_GB = int(os.environ.get("QWEN_KV_GB", 1)) if QWEN4 else 0  # KV Qwen4 ~20KB/token (10 lớp attn × 2 head × 256, f16) → 64K ≈ 1.3GB; 2GB làm RAM trống tụt còn 0.1GB → treo
# 32K (31744 + 1024) là mức lớn nhất vừa RAM 32GB: 16K ~9.7GB/worker; 40K (max Qwen3-8B) >20GB → OUT_OF_HOST_MEMORY.
MAX_PROMPT = 40960 if QWEN4 else 57344 if GPU else 31744  # Qwen4: 40960 + 8192 ra = 49K (đo 2026-12-07 cùng ramtrim admin: 49K RAM trống đáy 0.42GB, 56K bị bỏ vì hết KV pool 1GB)
MAX_NEW = 8192 if GPU else 1024  # NPU: trần cứng = MIN_RESPONSE_LEN của blob đã compile
# Giữ y hệt chat.py để dùng chung blob trong .npucache. PARALLEL_COMPILE: compile lần đầu nhanh ~1.6x (đo ở 4K).
NPU_CFG = {"MAX_PROMPT_LEN": MAX_PROMPT, "MIN_RESPONSE_LEN": 1024, "CACHE_DIR": ".npucache",
           "NPUW_PARALLEL_COMPILE": "YES", "COMPILATION_NUM_THREADS": 16,
           # opencode gửi lại cả hội thoại mỗi bước: cache KV phần đầu giống nhau → bước sau chờ chữ đầu 12s→1.5-3s (đo 6K). Khối 512 tốt nhất (256 lượt đầu chậm, 2048 lỗi).
           "NPUW_LLM_ENABLE_PREFIX_CACHING": "YES", "NPUW_LLM_PREFILL_CHUNK_SIZE": 512}
POOL = queue.Queue()
THINK_RE = re.compile(r"<think>.*?</think>", re.S)
TOOL_RE = re.compile(r"<tool_call>\s*(.*?)\s*</tool_call>", re.S)
TAGS = ("<think>", "<tool_call>", "<|im_end|>", "<|endoftext|>")  # 2 cái sau: Qwen4 giữ token đặc biệt khi giải mã
SPECIAL_END_RE = re.compile(r"<\|(im_end|endoftext)\|>")  # token kết thúc lọt vào khi giải mã giữ token đặc biệt
FUNC_RE = re.compile(r"<function=([^>\s]+)>(.*?)(?:</function>|$)", re.S)
PARAM_RE = re.compile(r"<parameter=([^>\s]+)>\n?(.*?)\n?</parameter>", re.S)


def json_or_str(v):
    """Giá trị parameter XML: số/bool/mảng/object theo JSON, còn lại là chuỗi nguyên văn."""
    try:
        x = json.loads(v)
        return x if not isinstance(x, str) else v
    except ValueError:
        return v


def build_history(body):
    msgs = []
    for m in body.get("messages", []):
        m = {**m, "content": text_of(m.get("content"))}
        if m["role"] == "developer":
            m["role"] = "system"
        if m["role"] == "system":
            m["content"] = slim_system(m["content"])
        if m.get("tool_calls"):  # template Qwen3.8 duyệt arguments|items → cần dict; opencode gửi chuỗi JSON
            m["tool_calls"] = [{**c, "function": {**c["function"], "arguments": json.loads(c["function"]["arguments"] or "{}")}}
                               if isinstance(c.get("function", {}).get("arguments"), str) else c for c in m["tool_calls"]]
        msgs.append(m)
    h = g.ChatHistory(msgs)
    tools = keep_tools(body.get("tools"))
    if tools:
        h.set_tools(tools)
    # Tắt thinking mặc định: NPU chậm, thinking tốn hàng trăm token mỗi bước agent. Bật khi client gửi reasoning_effort
    # hoặc câu hỏi cuối có "/think" (opencode chưa gửi reasoning_effort cho model này). Đo: 9.9 vs 9.11 không thinking
    # sai 13/13 lần, thinking đúng 4/4 (300-565 token, 27-49s).
    last = next((m["content"] for m in reversed(msgs) if m["role"] == "user"), "")
    ctx = {"enable_thinking": bool(body.get("reasoning_effort")) or "/think" in last}
    if THINK != "off":  # template chỉ nhận đúng các mức trong EFFORTS, mức khác thì dùng THINK
        effort = body.get("reasoning_effort")
        ctx = {"enable_thinking": True, "reasoning_effort": effort if effort in EFFORTS else THINK}
    h.set_extra_context(ctx)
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


def thought(text):
    """Phần đang nghĩ (sau <think>, tới </think> hoặc hết) → reasoning_content; giữ lại "</think>" đang viết dở."""
    if (i := text.find("<think>")) < 0:
        return ""
    t = text[i + 7:]
    if (j := t.find("</think>")) >= 0:
        return t[:j].lstrip()
    for k in range(7, 0, -1):
        if t.endswith("</think>"[:k]):
            return t[:-k].lstrip()
    return t.lstrip()


def parse(text):
    text = THINK_RE.sub("", text)
    text = text[:i] if (i := text.find("<think>")) >= 0 else text  # hết max_tokens khi đang nghĩ: bỏ phần nghĩ dở
    text = text.strip()
    calls = []
    for raw in TOOL_RE.findall(text):
        if (f := FUNC_RE.match(raw)):  # Qwen3.8: <function=name><parameter=k>\nv\n</parameter></function>
            j = {"name": f.group(1), "arguments": {k: json_or_str(v) for k, v in PARAM_RE.findall(f.group(2))}}
        else:  # Qwen3: JSON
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
    """Sinh trả lời; on_delta(str, khoá) nhận từng đoạn mới, khoá "content" hoặc "reasoning_content" (trả True để dừng, vd client ngắt)."""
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
        cfg.max_new_tokens = min(int(body.get("max_tokens") or body.get("max_completion_tokens") or MAX_NEW), MAX_NEW)
        if MTP:  # MTP của OpenVINO GenAI chỉ chạy greedy
            cfg.do_sample = False
            cfg.num_assistant_tokens = 2
        elif GPU:  # generation_config.json của Qwen3.8 để temperature 1.0 — quá ngẫu nhiên cho viết code
            cfg.temperature = 0.6
        # Không dùng presence_penalty: tiếng Việt lặp âm tiết nhiều, phạt 1.5 làm lỗi chữ x2 ("xung đốc", "ấn nhất");
        # đo work/score_gen.py: t0.6/p0.95 mặc định 7.9 lỗi/1000 tok, pp0.5 11.1, pp1.5 16.2, rp1.05 10.1, t0.5 10.0.
        if body.get("presence_penalty"):
            cfg.presence_penalty = float(body["presence_penalty"])
        cfg.apply_chat_template = False  # prompt đã áp template ở trên (cần nó để đếm token)
        # Qwen3.8 bật thinking: template đã mở sẵn "<think>\n" trong prompt → đầu ra chỉ có "</think>"; ghép lại để tách được.
        buf, sent, first = ["<think>"] if prompt.rstrip().endswith("<think>") else [], ["", ""], []

        def stream(piece):
            first or first.append(time.time())
            buf.append(piece)
            if on_delta:
                full = "".join(buf)
                # Gửi cả phần nghĩ: hết max_tokens khi còn nghĩ thì client vẫn thấy gì đó thay vì câu trả lời rỗng.
                for i, (f, key) in enumerate(((visible, "content"), (thought, "reasoning_content"))):
                    v = f(full)
                    if len(v) > len(sent[i]) and v.startswith(sent[i]):
                        stop = on_delta(v[len(sent[i]):], key)
                        sent[i] = v
                        if stop:
                            return True
            return False

        t = time.time()
        if QWEN4:  # Qwen4: </think>, <tool_call> là token đặc biệt → phải giữ khi giải mã, rồi lấy chữ từ stream
            out = pipe.generate(prompt, generation_config=cfg, streamer=g.TextStreamer(tok, stream, {"skip_special_tokens": False}))
            out = SPECIAL_END_RE.sub("", "".join(buf))
        else:
            out = pipe.generate(prompt, generation_config=cfg, streamer=stream)
            out = (buf[0] if buf[:1] == ["<think>"] else "") + (out if isinstance(out, str) else out.texts[0])  # LLMPipeline trả str, VLMPipeline trả VLMDecodedResults
        n_out = tok.encode(out, add_special_tokens=False).input_ids.get_size()
    finally:
        POOL.put(pipe)
    content, calls = parse(out)
    if on_delta and content.startswith(sent[0]) and len(content) > len(sent[0]):
        on_delta(content[len(sent[0]):])  # phần còn giữ lại cuối cùng
    dt = time.time() - t
    ttft = (first[0] if first else time.time()) - t  # chờ chữ đầu = xử lý prompt (phần mới so với lượt trước)
    # n_out đếm lại từ chữ (có "<think>" ghép thêm) nên có thể lệch ±1 so với số token thật → ">=" đủ để báo hết max_tokens
    finish = "tool_calls" if calls else "length" if n_out >= cfg.max_new_tokens else "stop"
    print(f"[res] {n_out} tok: chờ chữ đầu {ttft:.1f}s + sinh {n_out / max(dt - ttft, 1e-6):.1f} tok/s = {dt:.1f}s, {len(calls)} tool call, {finish}", flush=True)
    return content, calls, {"prompt_tokens": n_in, "completion_tokens": n_out, "total_tokens": n_in + n_out}, thought(out), finish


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

        def on_delta(text, key="content"):
            try:
                if not started:  # gửi header SSE khi có chữ đầu tiên, để lỗi trước đó vẫn trả được JSON
                    self.send_response(200)
                    self.send_header("Content-Type", "text/event-stream")
                    self.send_header("Cache-Control", "no-cache")
                    self.send_header("Connection", "close")
                    self.end_headers()
                    started.append(1)
                    sse({**base, "choices": [{"index": 0, "delta": {"role": "assistant", "content": ""}, "finish_reason": None}]})
                if text:
                    sse({**base, "choices": [{"index": 0, "delta": {key: text}, "finish_reason": None}]})
            except OSError:
                return True  # client đã ngắt → dừng sinh, trả worker cho request khác
            return False

        try:
            content, calls, usage, reasoning, finish = complete(body, on_delta if stream else None)
        except ValueError as e:
            code = "context_length_exceeded" if "MAX_PROMPT_LEN" in str(e) else "invalid_request"
            return self.send_json(400, {"error": {"message": str(e), "type": "invalid_request_error", "code": code}})
        except Exception as e:
            print(f"[err] {e}", flush=True)
            if started:
                self.close_connection = True
                return
            return self.send_json(500, {"error": {"message": str(e)}})
        if not stream:
            msg = {"role": "assistant", "content": content or None, **({"reasoning_content": reasoning} if reasoning else {}),
                   **({"tool_calls": calls} if calls else {})}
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
            if GPU:  # MTP cần tắt prefix caching (hạn chế hiện tại của GenAI); ChatHistory không dùng được → prompt dạng chuỗi
                sc = g.SchedulerConfig()
                # Qwen4 (GenAI nightly): MTP chạy được cùng prefix caching; tắt thì lỗi "linear attention cache ... exceeds cache size"
                sc.enable_prefix_caching = QWEN4 or not MTP
                if KV_GB:
                    sc.cache_size = KV_GB
                # Qwen4: draft MTP (1 lớp) mặc định tự cấp KV pool riêng 1GB; 4096 block đủ 32K+ token mà chỉ tốn ~0.1GB → RAM trống +1.1GB (đo 2026-12-07)
                dsc = g.SchedulerConfig()
                dsc.enable_prefix_caching, dsc.num_kv_blocks = True, 4096
                draft = {"draft_model": g.draft_model(MODEL_DIR, "GPU", **({"scheduler_config": dsc} if QWEN4 else {}))} if MTP else {}
                POOL.put(g.VLMPipeline(MODEL_DIR, "GPU", scheduler_config=sc, **GPU_CACHE, **draft))
            else:
                POOL.put(g.LLMPipeline(MODEL_DIR, "NPU", **NPU_CFG))
        except RuntimeError as e:
            if i == 0:
                raise
            print(f"Không nạp được worker {i + 1} (thiếu RAM?): {str(e).splitlines()[-1][:150]}", flush=True)
            WORKERS = i
            break
    print(f"{'GPU' + (' MTP' if MTP else ' prefix-cache') if GPU else 'NPU'} server sẵn sàng: http://127.0.0.1:{PORT}/v1  (model id: {MODEL}, {WORKERS} worker)", flush=True)
    ThreadingHTTPServer(("127.0.0.1", PORT), Handler).serve_forever()
