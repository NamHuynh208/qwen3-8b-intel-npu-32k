"""Lấy id các token có chữ Nga (Cyrillic) / Trung-Nhật-Hàn từ vocab GGUF → work/foreign_tokens.json (proxy dùng làm logit_bias cấm).
Đọc thẳng header GGUF (không cần gói gguf). Dùng: .venv/Scripts/python work/foreign_tokens.py <file.gguf>"""
import json
import re
import struct
import sys

# Chữ cần cấm: Cyrillic, CJK (Hán, kana, Hangul) và dấu câu CJK ("。", "，"...).
FOREIGN = re.compile(r"[Ѐ-ӿ　-ヿ㐀-䶿一-鿿가-힯＀-￯]")


def byte_decoder():
    """Đảo bảng bytes_to_unicode của BPE byte-level (GPT-2/Qwen): ký tự trong vocab → byte gốc."""
    bs = list(range(33, 127)) + list(range(161, 173)) + list(range(174, 256))
    cs = bs[:]
    n = 0
    for b in range(256):
        if b not in bs:
            bs.append(b); cs.append(256 + n); n += 1
    return {chr(c): b for b, c in zip(bs, cs)}


def read_tokens(path):
    f = open(path, "rb")
    rd = lambda fmt: struct.unpack("<" + fmt, f.read(struct.calcsize("<" + fmt)))[0]
    rs = lambda: f.read(rd("Q")).decode("utf-8", "replace")
    assert f.read(4) == b"GGUF", "không phải file GGUF"
    rd("I"); rd("Q"); n_kv = rd("Q")
    size = {0: "B", 1: "b", 2: "H", 3: "h", 4: "I", 5: "i", 6: "f", 7: "?", 10: "Q", 11: "q", 12: "d"}

    def val(t):
        if t == 8:
            return rs()
        if t == 9:
            et, n = rd("I"), rd("Q")
            if et == 8:
                return [rs() for _ in range(n)]
            f.seek(n * struct.calcsize(size[et]), 1)
            return None
        return rd(size[t])

    for _ in range(n_kv):
        key = rs(); v = val(rd("I"))
        if key == "tokenizer.ggml.tokens":
            return v
    raise SystemExit("không thấy tokenizer.ggml.tokens")


if __name__ == "__main__":
    dec = byte_decoder()
    ids = []
    for i, tok in enumerate(read_tokens(sys.argv[1])):
        try:
            text = bytes(dec[c] for c in tok).decode("utf-8", "ignore")
        except KeyError:  # token đặc biệt (<|im_start|>...) không theo bảng byte
            continue
        if FOREIGN.search(text):
            ids.append(i)
    # tự kiểm: chữ Việt và code phải không bị cấm
    assert not FOREIGN.search("Tiếng Việt có dấu: ắ ặ ữ ỡ đ; def f(x): return x"), "regex cấm nhầm chữ Việt"
    json.dump(ids, open("work/foreign_tokens.json", "w"))
    print(f"{len(ids)} token bị cấm")
