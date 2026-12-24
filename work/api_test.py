"""Thử server OpenAI local (mặc định :8766): trả lời thường, tool call, gửi kết quả tool, stream. In thời gian + nội dung."""
import json
import sys
import time
import urllib.request

URL = f"http://127.0.0.1:{sys.argv[1] if len(sys.argv) > 1 else 8766}/v1/chat/completions"
TOOL = {"type": "function", "function": {"name": "read", "description": "Read a file", "parameters": {
    "type": "object", "properties": {"path": {"type": "string"}}, "required": ["path"]}}}


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    t = time.time()
    r = json.load(urllib.request.urlopen(urllib.request.Request(URL, json.dumps(
        {"messages": [{"role": "user", "content": "Viết hàm Python kiểm tra số nguyên tố, ngắn gọn."}], "max_tokens": 1500}).encode(),
        {"Content-Type": "application/json"}), timeout=900))
    print("1) thường:", round(time.time() - t, 1), "s", r["usage"], repr(r["choices"][0]["message"]["content"][:200]))
    msgs = [{"role": "system", "content": "You are a coding agent."}, {"role": "user", "content": "Đọc file proxy.py giúp tôi."}]
    t = time.time()
    r = json.load(urllib.request.urlopen(urllib.request.Request(URL, json.dumps({"messages": msgs, "tools": [TOOL], "max_tokens": 1500}).encode(),
                                                                {"Content-Type": "application/json"}), timeout=900))
    m = r["choices"][0]["message"]
    print("2) tool:", round(time.time() - t, 1), "s", r["choices"][0]["finish_reason"], m.get("tool_calls"), repr((m.get("content") or "")[:100]))
    assert m.get("tool_calls") and json.loads(m["tool_calls"][0]["function"]["arguments"]).get("path", "").endswith("proxy.py")
    msgs += [{"role": "assistant", "content": "", "tool_calls": m["tool_calls"]},
             {"role": "tool", "tool_call_id": m["tool_calls"][0]["id"], "content": open("proxy.py", encoding="utf-8").read()}]
    for k in (1, 2):  # lần 2 gửi lại y hệt: prefix cache phải làm chờ chữ đầu ngắn lại
        t = time.time()
        r = json.load(urllib.request.urlopen(urllib.request.Request(URL, json.dumps({"messages": msgs, "tools": [TOOL], "max_tokens": 1500}).encode(),
                                                                    {"Content-Type": "application/json"}), timeout=900))
        print(f"3.{k}) sau tool:", round(time.time() - t, 1), "s", r["usage"], repr(r["choices"][0]["message"]["content"][:160]))
    t = time.time()
    resp = urllib.request.urlopen(urllib.request.Request(URL, json.dumps({"messages": msgs[:2], "tools": [TOOL], "stream": True, "max_tokens": 1500}).encode(),
                                                         {"Content-Type": "application/json"}), timeout=900)
    chunks = [json.loads(l[6:]) for l in resp.read().decode().splitlines() if l.startswith("data: {")]
    calls = [c for ch in chunks for d in [ch["choices"][0]["delta"]] if ch["choices"] for c in d.get("tool_calls", [])]
    text = "".join(ch["choices"][0]["delta"].get("content") or "" for ch in chunks if ch["choices"])
    print("4) stream:", round(time.time() - t, 1), "s", len(chunks), "chunk, tool:", [c["function"] for c in calls], "chữ:", repr(text[:80]))
    assert calls and "<" not in text, "stream phải có tool call và không lộ thẻ"
    print("OK")
