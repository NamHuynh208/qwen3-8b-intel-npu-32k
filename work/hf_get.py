"""Tải repo Hugging Face bằng nhiều kết nối song song (hf CLI hay đứng), tải tiếp được khi bị ngắt.
Dùng: .venv/Scripts/python work/hf_get.py <repo_id> <thư_mục_đích> [số_luồng=6]"""
import concurrent.futures as cf
import hashlib
import json
import os
import sys
import urllib.request

REPO, DEST = sys.argv[1], sys.argv[2]
N = int(sys.argv[3]) if len(sys.argv) > 3 else 6
BASE = f"https://huggingface.co/{REPO}/resolve/main/"
CHUNK = 1 << 20


def get_range(url, path, start, end):
    """Tải byte [start, end] vào file part; part đã có thì tải tiếp từ chỗ dừng."""
    have = os.path.getsize(path) if os.path.exists(path) else 0
    if start + have > end:
        return
    req = urllib.request.Request(url, headers={"Range": f"bytes={start + have}-{end}"})
    with urllib.request.urlopen(req, timeout=60) as r, open(path, "ab") as f:
        while b := r.read(CHUNK):
            f.write(b)


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while b := f.read(64 * CHUNK):
            h.update(b)
    return h.hexdigest()


def fetch(name, size, oid=None):
    out = os.path.join(DEST, name)
    if os.path.exists(out) and os.path.getsize(out) == size:
        return f"{name}: đã có"
    os.makedirs(os.path.dirname(out) or ".", exist_ok=True)
    n = N if size > 200 * CHUNK else 1
    step = -(-size // n)
    parts = [(f"{out}.part{i}", i * step, min(size, (i + 1) * step) - 1) for i in range(n)]
    for attempt in range(20):  # mạng chập chờn: thử lại, mỗi part tải tiếp
        try:
            with cf.ThreadPoolExecutor(n) as ex:
                list(ex.map(lambda p: get_range(BASE + name, *p), parts))
            break
        except OSError as e:
            print(f"{name}: lỗi {e}, thử lại ({attempt + 1})", flush=True)
    got = sum(os.path.getsize(p) for p, _, _ in parts)
    assert got == size, f"{name}: tải {got} / {size} byte"
    with open(out, "wb") as f:
        for p, _, _ in parts:
            with open(p, "rb") as src:
                while b := src.read(64 * CHUNK):
                    f.write(b)
            os.remove(p)
    if oid and sha256(out) != oid:  # file LFS: so SHA256 với Hugging Face
        os.rename(out, out + ".bad")
        raise SystemExit(f"{name}: SAI SHA256, đã đổi tên thành .bad")
    return f"{name}: xong {size / 1e9:.2f} GB" + (" (SHA256 khớp)" if oid else "")


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    files = json.load(urllib.request.urlopen(f"https://huggingface.co/api/models/{REPO}/tree/main?recursive=1"))
    files = [(f["path"], f["size"], f.get("lfs", {}).get("oid")) for f in files if f["type"] == "file"]
    for name, size, oid in sorted(files, key=lambda x: x[1]):  # file nhỏ trước để sớm kiểm tra được config
        print(fetch(name, size, oid), flush=True)
