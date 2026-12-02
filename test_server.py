"""Kiểm tra phần lọc/parse của server.py (không nạp model). Dùng: .venv/Scripts/python test_server.py"""
import json

import server as s

# Stream: chữ hiện dần, không lộ <think> / <tool_call> / tag viết dở, và luôn là tiền tố của chữ cuối.
out = '<think>\nhmm\n</think>\n\nĐây là file.<tool_call>\n{"name": "read", "arguments": {"path": "a.py"}}\n</tool_call>'
seen = [s.visible(out[:i]) for i in range(len(out) + 1)]
assert all("<" not in v for v in seen), seen
assert all(b.startswith(a) for a, b in zip(seen, seen[1:])), "visible phải tăng dần"
content, calls = s.parse(out)
assert content == "Đây là file." and seen[-1] == content
assert calls[0]["function"]["name"] == "read" and json.loads(calls[0]["function"]["arguments"]) == {"path": "a.py"}

# System prompt: giữ prompt agent + <env>, bỏ Code Mode / md / plugin.
sysmsg = ("Agent prompt.\n# Your Model\n- Name: Q\n# Code Mode\nxx\nInstructions from: C:/AGENTS.md\nmd\n"
          "<env>\n  Working directory: D:/x\n</env>\nPONYTAIL MODE\n# Ponytail\nyy")
slim = s.slim_system(sysmsg)
assert "Agent prompt." in slim and "Working directory: D:/x" in slim, slim
assert all(x not in slim for x in ("Code Mode", "AGENTS", "PONYTAIL", "# Ponytail")), slim

tools = [{"type": "function", "function": {"name": n, "parameters": {}}} for n in ("read", "skill", "subagent", "shell", "execute")]
h, n = s.build_history({"messages": [{"role": "system", "content": sysmsg}, {"role": "user", "content": "hi"}], "tools": tools})
assert n == 2 and [t["function"]["name"] for t in h.get_tools()] == ["read", "shell"]

# Thinking: chỉ bật khi câu hỏi CUỐI có /think (hoặc reasoning_effort).
def think(*users, **kw):
    return s.build_history({"messages": [{"role": "user", "content": u} for u in users], **kw})[0].get_extra_context()["enable_thinking"]
assert not think("hi") and think("9.9 hay 9.11 lớn hơn /think") and not think("/think a", "b") and think("hi", reasoning_effort="high")
print("OK")
