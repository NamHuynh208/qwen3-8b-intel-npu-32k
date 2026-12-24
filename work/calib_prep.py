"""Chuẩn bị dữ liệu đếm expert cho Kaggle: tách token work/calib/calib.jsonl bằng tokenizer OpenVINO của Qwen4,
tính sẵn embedding n-gram (PLE) bằng model n-gram OpenVINO trên CPU (bảng 41GB bf16 không cần tải lên Kaggle).
Ra: work/calib/ids.npy (int32, nối liền), offsets.npy (ranh giới đoạn), ngram.npy (float16 [N, 2048]).
Dùng: .venv-ovnightly/Scripts/python work/calib_prep.py [max_token_mỗi_đoạn=4096] [tệp_jsonl=calib.jsonl]"""
import json
import os
import sys
import time

import numpy as np

MAX_T = int(sys.argv[1]) if len(sys.argv) > 1 else 4096
MODEL = "models/qwen4-35b-a3b-ov"
DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "calib")
SRC = sys.argv[2] if len(sys.argv) > 2 else "calib.jsonl"  # tệp khác (vd calib_wiki.jsonl) → ra thư mục con cùng tên
OUT = DIR if SRC == "calib.jsonl" else os.path.join(DIR, SRC.removeprefix("calib_").removesuffix(".jsonl"))
EOS = 248044  # eos_token_id trong config gốc: n-gram đầu đoạn đệm bằng eos (giống HF khi không có cache)

if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    import openvino as ov
    os.makedirs(OUT, exist_ok=True)
    import openvino_genai as g
    tok = g.Tokenizer(MODEL)
    probe = list(tok.encode("<|im_start|>user", add_special_tokens=False).input_ids.data[0])
    assert len(probe) == 2, f"<|im_start|> phải là 1 token đặc biệt, ra {probe}"
    ngram = ov.Core().compile_model(f"{MODEL}/openvino_ngram_embeddings_model.xml", "CPU")
    ids, offs, embs, t = [], [0], [], time.time()
    for line in open(os.path.join(DIR, SRC), encoding="utf-8"):
        x = np.array(tok.encode(json.loads(line)["text"], add_special_tokens=False).input_ids.data[0][:MAX_T], dtype=np.int64)
        r = ngram({"input_ids": x[None], "ngram_history": np.full((1, 2), EOS, dtype=np.int64)})
        embs.append(r["ngram_embeddings"][0, :, 0, :].astype(np.float16))
        ids.append(x.astype(np.int32))
        offs.append(offs[-1] + len(x))
    np.save(os.path.join(OUT, "ids.npy"), np.concatenate(ids))
    np.save(os.path.join(OUT, "offsets.npy"), np.array(offs, dtype=np.int64))
    np.save(os.path.join(OUT, "ngram.npy"), np.concatenate(embs))
    print(f"{len(ids)} đoạn, {offs[-1]} token, {time.time() - t:.0f}s → {OUT}")
