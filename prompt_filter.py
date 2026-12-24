"""Lọc request opencode cho model local (dùng chung server.py và proxy.py): system gọn + ít tool → prefill nhanh, không theo quy tắc toàn cục."""
import re

# Chỉ cho Qwen: bỏ skill/subagent/code-mode/ảnh, giữ tool sửa code cơ bản + webfetch/websearch (không có thì model tự cào HTML bằng shell).
KEEP_TOOLS = {"read", "write", "edit", "glob", "grep", "shell", "bash", "list", "webfetch", "websearch"}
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


def keep_tools(tools):
    return [t for t in tools or [] if t.get("function", {}).get("name") in KEEP_TOOLS]
