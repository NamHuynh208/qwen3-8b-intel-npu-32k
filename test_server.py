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

# Qwen3.8: tool call dạng XML, giá trị nhiều dòng giữ nguyên, số → int.
x = ('Sửa nhé.\n\n<tool_call>\n<function=edit>\n<parameter=path>\na.py\n</parameter>\n<parameter=new>\ndef f():\n    return 1\n'
     '</parameter>\n<parameter=line>\n3\n</parameter>\n</function>\n</tool_call>')
content, calls = s.parse(x)
assert content == "Sửa nhé." and calls[0]["function"]["name"] == "edit", (content, calls)
assert json.loads(calls[0]["function"]["arguments"]) == {"path": "a.py", "new": "def f():\n    return 1", "line": 3}, calls
assert all("<" not in s.visible(x[:i]) for i in range(len(x) + 1))
x = "Xong.<|im_end|>"  # Qwen4 stream giữ token đặc biệt: token kết thúc không được lộ ra
assert all("<" not in s.visible(x[:i]) for i in range(len(x) + 1)) and s.visible(x) == "Xong."

# Lịch sử: arguments chuỗi JSON (opencode) → dict cho template.
h, _ = s.build_history({"messages": [{"role": "assistant", "content": "", "tool_calls": [
    {"id": "c1", "type": "function", "function": {"name": "read", "arguments": '{"path": "a.py"}'}}]}]})
assert h.get_messages()[0]["tool_calls"][0]["function"]["arguments"] == {"path": "a.py"}
# Qwen3.8 thinking: server ghép "<think>" vào đầu (template đã mở sẵn) → stream không lộ suy nghĩ, parse tách đúng.
x = "<think>" + "Cần kiểm tra tên biến.\n</think>\n\nXong.<tool_call>\n<function=read>\n<parameter=path>\na.py\n</parameter>\n</function>\n</tool_call>"
assert all("Cần kiểm tra" not in s.visible(x[:i]) for i in range(len(x) + 1))
assert s.parse(x)[0] == "Xong." and s.parse(x)[1][0]["function"]["name"] == "read"
assert s.parse("<think>đang nghĩ dở vì hết max_tokens") == ("", []), "think chưa đóng không được lọt ra content"
# Phần nghĩ → reasoning_content: tăng dần, không lộ tag, đóng hay chưa đóng đều lấy được.
seen = [s.thought(x[:i]) for i in range(len(x) + 1)]
assert all("<" not in v for v in seen) and all(b.startswith(a) for a, b in zip(seen, seen[1:])), seen
assert seen[-1] == "Cần kiểm tra tên biến.\n" and s.thought("<think>\nđang nghĩ dở") == "đang nghĩ dở" and s.thought("Xong.") == ""
s.THINK = "low"  # chế độ GPU: luôn nghĩ, effort low; client gửi effort hợp lệ thì theo client
ctx = lambda **kw: s.build_history({"messages": [{"role": "user", "content": "hi"}], **kw})[0].get_extra_context()
assert ctx() == {"enable_thinking": True, "reasoning_effort": "low"}
assert ctx(reasoning_effort="xhigh")["reasoning_effort"] == "xhigh" and ctx(reasoning_effort="high")["reasoning_effort"] == "low"
# proxy.py (Qwen4/llama-server): lọc system + tool như server, giữ nguyên tin nhắn khác; không còn tool nào thì bỏ khoá tools.
import proxy
b = proxy.filter_body({"messages": [{"role": "system", "content": sysmsg}, {"role": "user", "content": "AGENTS"}], "tools": tools})
assert b["messages"][0]["content"] == slim and b["messages"][1]["content"] == "AGENTS"
assert [t["function"]["name"] for t in b["tools"]] == ["read", "shell"]
assert b.get("logit_bias", []) == proxy.BAN, "có work/foreign_tokens.json thì proxy phải cấm token Nga/Trung"
assert proxy.keep_tools([{"function": {"name": "webfetch"}}]) and "tools" not in proxy.filter_body({"messages": [], "tools": tools[1:3]})
print("OK")
