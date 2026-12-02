r"""Export model HF → OpenVINO INT4 cho NPU, nén có dữ liệu mẫu (AWQ / scale estimation / GPTQ).
Dùng: .venv\Scripts\python work\export_ov.py <hf_dir> <out_dir> [--group -1] [--awq] [--se] [--gptq] [--n 128]
Dữ liệu mẫu = giống lúc dùng thật: wiki tiếng Việt + tiếng Anh + prompt chat có tool (khung opencode).
"""
import argparse
import glob
import json
import os
import shutil
import time

from fix_rope import fix_rope
from optimum.intel import OVModelForCausalLM, OVWeightQuantizationConfig
from transformers import AutoTokenizer

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CHAT_QS = ["Giải thích sự khác nhau giữa list và tuple trong Python.", "Viết hàm JavaScript debounce.",
           "Tìm lỗi trong đoạn code này: for i in range(10) print(i)", "Tóm tắt lịch sử Hà Nội trong 5 câu.",
           "Đọc file server.py và cho biết nó làm gì.", "Refactor this function to use async/await.",
           "Dịch sang tiếng Anh: Hôm nay trời đẹp quá.", "Chạy test và sửa lỗi nếu có.",
           "How do I reverse a linked list in C?", "Liệt kê các file .py trong thư mục hiện tại."]


def calib_texts(tok, n, seq):
    t = json.load(open(os.path.join(ROOT, "work", "texts.json"), encoding="utf-8"))
    cut = lambda s: tok.decode(tok(s).input_ids[:seq])  # noqa: E731
    k = n * 3 // 8
    out = [cut(s) for s in t["vi"][:k]] + [cut(s) for s in t["en_train"][:k]]
    req = json.load(open(os.path.join(ROOT, "last_request.json"), encoding="utf-8"))
    keep = {"read", "write", "edit", "glob", "grep", "shell", "bash", "list"}
    tools = [x for x in req.get("tools") or [] if x.get("function", {}).get("name") in keep]
    sysmsg = "You are a coding assistant running locally. Be concise. Use tools when needed. Answer in the user's language."
    i = 0
    while len(out) < n:
        q = CHAT_QS[i % len(CHAT_QS)]
        msgs = [{"role": "system", "content": sysmsg}, {"role": "user", "content": q}]
        # một nửa có tool, một nửa chat thường; nối thêm đoạn wiki làm "câu trả lời" để có chuỗi đủ dài
        s = tok.apply_chat_template(msgs, tools=tools if i % 2 == 0 else None, tokenize=False,
                                    add_generation_prompt=True, enable_thinking=False)
        out.append(cut(s + t["vi" if i % 2 else "en_train"][k + i]))
        i += 1
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("src")
    ap.add_argument("out")
    ap.add_argument("--group", type=int, default=-1)
    ap.add_argument("--asym", action="store_true")
    ap.add_argument("--bits", type=int, default=4)
    ap.add_argument("--awq", action="store_true")
    ap.add_argument("--se", action="store_true")
    ap.add_argument("--gptq", action="store_true")
    ap.add_argument("--ratio", type=float, default=1.0, help="tỉ lệ lớp INT4; phần còn lại INT8 (lớp nhạy nhất)")
    ap.add_argument("--n", type=int, default=128)
    ap.add_argument("--seq", type=int, default=512)
    ap.add_argument("--stats", help="thư mục cache thống kê activation (dùng lại giữa các lần nén cùng model)")
    ap.add_argument("--tok_from", default=os.path.join(ROOT, "models", "qwen3-8b-npu"),
                    help="thư mục có openvino_tokenizer/detokenizer sẵn (cùng tokenizer Qwen3)")
    a = ap.parse_args()
    t0 = time.time()
    tok = AutoTokenizer.from_pretrained(a.src)
    kw = dict(bits=a.bits, sym=not a.asym, group_size=a.group, ratio=a.ratio, tokenizer=a.src)
    if a.ratio < 1:
        kw["backup_precision"] = "int8_sym"  # mặc định int8_asym: NPU chỉ 3.6 tok/s (đo g128 r0.8)
    if a.awq or a.se or a.gptq:
        kw.update(dataset=calib_texts(tok, a.n, a.seq), num_samples=a.n, scale_estimation=a.se or None,
                  gptq=a.gptq or None, quant_method="awq" if a.awq else "default")
    if a.stats:
        kw["statistics_path"] = a.stats
    if a.bits == 8:
        kw.pop("group_size"), kw.pop("ratio")
    cfg = OVWeightQuantizationConfig(**kw)
    print("config:", {k: v for k, v in kw.items() if k != "dataset"}, flush=True)
    m = OVModelForCausalLM.from_pretrained(a.src, export=True, compile=False, quantization_config=cfg, load_in_8bit=False)
    m.save_pretrained(a.out)
    tok.save_pretrained(a.out)
    for f in glob.glob(os.path.join(a.tok_from, "openvino_*tokenizer.*")):
        shutil.copy(f, a.out)
    for f in ("generation_config.json",):
        if os.path.exists(os.path.join(a.src, f)):
            shutil.copy(os.path.join(a.src, f), a.out)
    fix_rope(a.out)  # thiếu bước này NPU đọc sai token liền nhau khi prompt > 2048 token
    print(f"xong {a.out} trong {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
