"""So 2 model qua API OpenAI-compatible: 5 bài code 1 lượt (chấm bằng test ẩn) + tốc độ.
Dùng: python bench.py <base_url> <model> <tên_kết_quả> [reasoning_effort=low]"""
import json, re, subprocess, sys, tempfile, textwrap, time, urllib.request, pathlib

BASE, MODEL, NAME = sys.argv[1], sys.argv[2], sys.argv[3]
EFFORT = sys.argv[4] if len(sys.argv) > 4 else "low"
OUT = pathlib.Path(__file__).with_name(f"res_{NAME}.json")

TASKS = {
"slug": ("Viết hàm Python `slugify(s: str) -> str` (chỉ dùng thư viện chuẩn): bỏ dấu tiếng Việt (kể cả đ/Đ → d), "
         "chữ thường, mọi chuỗi ký tự không phải chữ/số thành một dấu '-', bỏ '-' ở đầu/cuối.",
 """
assert slugify("Xin chào Việt Nam!") == "xin-chao-viet-nam"
assert slugify("  Đường   Đi -- Hà Nội  ") == "duong-di-ha-noi"
assert slugify("Phở bò 100%") == "pho-bo-100"
assert slugify("___") == ""
assert slugify("Ưu tiên: Ổn định") == "uu-tien-on-dinh"
"""),
"settle": ("Viết hàm Python `settle(balances: dict[str, int]) -> list[tuple[str, str, int]]`: balances là số dư từng người "
           "(dương = được nhận, âm = phải trả, tổng = 0). Trả danh sách giao dịch (người_trả, người_nhận, số_tiền > 0) "
           "để mọi người về 0, dùng thuật toán tham lam: mỗi bước người nợ nhiều nhất trả cho người được nhận nhiều nhất "
           "(hoà thì theo tên tăng dần). Nếu tổng khác 0 thì raise ValueError.",
 """
r = settle({"An": 50, "Binh": -30, "Chi": -20})
assert sorted(r) == [("Binh", "An", 30), ("Chi", "An", 20)], r
assert settle({"a": 0, "b": 0}) == []
r = settle({"a": 100, "b": -60, "c": 20, "d": -60})
bal = {"a": 100, "b": -60, "c": 20, "d": -60}
for f, t, x in r:
    assert x > 0; bal[f] += x; bal[t] -= x
assert all(v == 0 for v in bal.values()) and len(r) <= 3, r
try:
    settle({"a": 1}); assert False
except ValueError:
    pass
"""),
"lru": ("Viết class Python `TTLCache(capacity: int, ttl: float, clock=time.monotonic)` với `get(key, default=None)` và "
        "`set(key, value)`: hết hạn sau ttl giây (theo clock), vượt capacity thì bỏ phần tử ít dùng gần đây nhất (get/set "
        "đều tính là dùng), `len()` chỉ đếm phần tử chưa hết hạn.",
 """
t = [0.0]
c = TTLCache(2, 10, clock=lambda: t[0])
c.set("a", 1); c.set("b", 2); c.get("a"); c.set("c", 3)
assert c.get("b") is None and c.get("a") == 1 and c.get("c") == 3
t[0] = 11
assert c.get("a", "x") == "x" and len(c) == 0
c.set("d", 4); t[0] = 15; c.set("d", 5); t[0] = 24
assert c.get("d") == 5
"""),
"sql": ("Có SQLite schema: members(id INTEGER PK, name TEXT), expenses(id INTEGER PK, payer_id INTEGER, amount INTEGER), "
        "shares(expense_id INTEGER, member_id INTEGER, amount INTEGER). Viết hàm Python `balances(conn) -> dict[str, int]` "
        "trả {tên: tổng đã trả − tổng phần phải chịu} cho MỌI thành viên (kể cả người không có giao dịch → 0). "
        "Dùng sqlite3, tránh lỗi tên cột mơ hồ.",
 """
import sqlite3
conn = sqlite3.connect(":memory:")
conn.executescript('''create table members(id integer primary key, name text);
create table expenses(id integer primary key, payer_id integer, amount integer);
create table shares(expense_id integer, member_id integer, amount integer);
insert into members values (1,'An'),(2,'Binh'),(3,'Chi'),(4,'Dung');
insert into expenses values (1,1,90),(2,2,30),(3,1,10);
insert into shares values (1,1,30),(1,2,30),(1,3,30),(2,1,10),(2,2,10),(2,3,10),(3,2,10);''')
assert balances(conn) == {"An": 60, "Binh": -20, "Chi": -40, "Dung": 0}, balances(conn)
"""),
"fix": ("Sửa mọi bug trong đoạn code sau, giữ nguyên tên hàm/chữ ký, trả lại TOÀN BỘ code đã sửa:\n```python\n"
        "def parse_duration(s):\n    \"\"\"'1h30m', '45s', '2h', '1h2m3s' -> số giây; chuỗi rỗng/sai định dạng -> ValueError\"\"\"\n"
        "    units = {'h': 3600, 'm': 60, 's': 1}\n    total, num = 0, ''\n    for ch in s:\n"
        "        if ch.isdigit():\n            num += ch\n        elif ch in units:\n"
        "            total += int(num) * units[ch]\n        else:\n            raise ValueError(s)\n    return total\n\n"
        "def paginate(items, page, size):\n    \"\"\"page bắt đầu từ 1; trả (trang_items, tổng_số_trang); page ngoài khoảng -> []\"\"\"\n"
        "    pages = len(items) // size\n    start = page * size\n    return items[start:start + size], pages\n```",
 """
assert parse_duration("1h30m") == 5400 and parse_duration("45s") == 45 and parse_duration("1h2m3s") == 3723
for bad in ["", "h", "10", "1x", "1hm"]:
    try:
        parse_duration(bad); assert False, bad
    except ValueError:
        pass
assert paginate(list(range(10)), 1, 3) == ([0, 1, 2], 4)
assert paginate(list(range(10)), 4, 3) == ([9], 4)
assert paginate(list(range(10)), 5, 3) == ([], 4) and paginate(list(range(10)), 0, 3) == ([], 4)
assert paginate([], 1, 3) == ([], 0)
"""),
}


def chat(prompt, max_tokens=4096):
    body = {"model": MODEL, "messages": [{"role": "user", "content": prompt}], "stream": True,
            "max_tokens": max_tokens, "reasoning_effort": EFFORT, "chat_template_kwargs": {"reasoning_effort": EFFORT}}
    req = urllib.request.Request(BASE + "/chat/completions", json.dumps(body).encode(), {"Content-Type": "application/json"})
    t0, first, text, n = time.time(), None, "", 0
    with urllib.request.urlopen(req, timeout=3600) as r:
        for line in r:
            line = line.decode().strip()
            if not line.startswith("data:") or line == "data: [DONE]":
                continue
            d = json.loads(line[5:])
            if not d.get("choices"):
                continue
            delta = d["choices"][0]["delta"]
            piece = (delta.get("content") or "") + (delta.get("reasoning_content") or "")
            if piece:
                first = first or time.time()
                n += 1
            text += delta.get("content") or ""
    end = time.time()
    return text, (first or end) - t0, end - t0, n


def run_test(code, test):
    blocks = re.findall(r"```(?:python|py)?\n(.*?)```", code, re.S)
    src = max(blocks, key=len) if blocks else code
    with tempfile.NamedTemporaryFile("w", suffix=".py", delete=False, encoding="utf-8") as f:
        f.write("import time\n" + src + "\n" + textwrap.dedent(test) + "\nprint('PASS')\n")
    try:
        p = subprocess.run([sys.executable, f.name], capture_output=True, text=True, timeout=60)
    except subprocess.TimeoutExpired:  # code sinh ra treo (vòng lặp vô hạn) → trượt, đo tiếp bài khác
        return False, "timeout 60s"
    return "PASS" in (p.stdout or ""), ((p.stderr or "").strip().splitlines() or [""])[-1][:200]  # stderr có lúc None (Windows, code sinh ra lạ)


res = {}
ONLY = __import__("os").environ.get("ONLY", "").split(",")
for k, (prompt, test) in TASKS.items():
    if ONLY != [""] and k not in ONLY:
        continue
    for attempt in range(3):  # 27B đôi khi 500 do thiếu cache lúc RAM căng → thử lại
        try:
            text, ttft, total, chunks = chat(prompt + "\nChỉ trả về code trong một khối ```python.")
            break
        except urllib.error.HTTPError as e:
            print(k, "HTTP", e.code, "thử lại", flush=True); time.sleep(30)
    else:
        res[k] = {"pass": False, "err": "server 500", "ttft": 0, "total": 0, "chunks": 0}; continue
    ok, err = run_test(text, test)
    res[k] = {"pass": ok, "err": err, "ttft": round(ttft, 1), "total": round(total, 1), "chunks": chunks}
    print(k, res[k], flush=True)
    OUT.with_name(f"{NAME}_{k}.md").write_text(text, encoding="utf-8")
OUT.write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")
print("PASS", sum(v["pass"] for v in res.values()), "/", len(res), "tổng", round(sum(v["total"] for v in res.values())), "s")
