r"""Proxy lọc prompt đặt trước llama-server (Qwen4): opencode → :8766 (proxy) → :8767 (llama-server).
Request chat/completions: system chỉ giữ prompt agent + <env>, tool chỉ giữ read/write/edit/glob/grep/shell (prompt_filter.py).
Phản hồi (cả SSE stream) chuyển nguyên vẹn. Dùng: .venv\Scripts\python proxy.py [cổng_nghe=8766] [cổng_llama=8767]"""
import http.client
import json
import os
import sys
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

from prompt_filter import keep_tools, slim_system, text_of

PORT = int(sys.argv[1]) if len(sys.argv) > 1 else 8766
UPSTREAM = int(sys.argv[2]) if len(sys.argv) > 2 else 8767
# Token chứa chữ Nga/Trung/Nhật/Hàn của vocab Qwen4 (work/foreign_tokens.py tạo): cấm để model không chèn "这是", "буffer"...
BAN_FILE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "work", "foreign_tokens.json")
BAN = [[i, False] for i in json.load(open(BAN_FILE))] if os.path.exists(BAN_FILE) else []


def filter_body(body):
    if BAN:
        body.setdefault("logit_bias", BAN)
    for m in body.get("messages", []):
        if m.get("role") in ("system", "developer"):
            m["content"] = slim_system(text_of(m.get("content")))
    if "tools" in body:
        body["tools"] = keep_tools(body["tools"])
        if not body["tools"]:
            del body["tools"]
    return body


class Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def forward(self):
        data = self.rfile.read(int(self.headers.get("Content-Length") or 0))
        if self.command == "POST" and self.path.endswith("/chat/completions"):
            body = filter_body(json.loads(data))
            data = json.dumps(body, ensure_ascii=False).encode()
            sys_len = sum(len(text_of(m.get("content"))) for m in body.get("messages", []) if m.get("role") == "system")
            print(f"[req] {len(body.get('messages', []))} msg, tool [{','.join(t['function']['name'] for t in body.get('tools', []))}], system {sys_len} ký tự", flush=True)
        up = http.client.HTTPConnection("127.0.0.1", UPSTREAM, timeout=3600)
        try:
            up.request(self.command, self.path, data or None, {"Content-Type": self.headers.get("Content-Type", "application/json")})
            r = up.getresponse()
        except OSError as e:  # llama-server chưa nạp xong / đã tắt
            msg = json.dumps({"error": {"message": f"llama-server :{UPSTREAM} không phản hồi: {e}"}}).encode()
            self.send_response(502); self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(msg))); self.end_headers(); self.wfile.write(msg)
            return
        self.send_response(r.status)
        self.send_header("Content-Type", r.getheader("Content-Type", "application/json"))
        self.send_header("Transfer-Encoding", "chunked")
        self.end_headers()
        try:
            while chunk := r.read1(65536):  # read1: chuyển ngay từng mẩu SSE, không đợi đủ bộ đệm
                self.wfile.write(b"%x\r\n%s\r\n" % (len(chunk), chunk)); self.wfile.flush()
            self.wfile.write(b"0\r\n\r\n")
        except OSError:  # opencode ngắt giữa chừng (Esc): bỏ qua, không in traceback
            self.close_connection = True
        finally:
            r.close(); up.close()  # đóng cả response (giữ fd riêng) lẫn socket tới llama-server ngay → nó thấy mất client và dừng sinh

    do_GET = do_POST = forward

    def log_message(self, *a):
        pass


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    print(f"proxy lọc prompt: http://127.0.0.1:{PORT}/v1 → llama-server :{UPSTREAM}, cấm {len(BAN)} token Nga/Trung", flush=True)
    ThreadingHTTPServer(("127.0.0.1", PORT), Handler).serve_forever()
