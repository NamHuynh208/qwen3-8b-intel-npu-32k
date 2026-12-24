"""Tính embedding n-gram (PLE) của Qwen4 từ ids.npy/offsets.npy bằng model n-gram OpenVINO (CPU) → ngram.npy (float16 [N, 2048]).
Dùng trên Kaggle để khỏi tải lên file ngram.npy 1.6GB: model n-gram tải từ OpenVINO/Qwen4-35B-A3B-int4-ov nếu không có sẵn.
Cần openvino nightly ≥2027.0.0.dev20261202. Dùng: python ngram_from_ids.py <thư_mục_ids> [thư_mục_model_ov] [thư_mục_ra]"""
import os
import sys
import time

import numpy as np

REPO = "OpenVINO/Qwen4-35B-A3B-int4-ov"
XML = "openvino_ngram_embeddings_model.xml"
EOS = 248044  # n-gram đầu đoạn đệm bằng eos (giống HF khi không có cache)

if __name__ == "__main__":
    import openvino as ov
    data = sys.argv[1]
    mdir = sys.argv[2] if len(sys.argv) > 2 else None
    out = sys.argv[3] if len(sys.argv) > 3 else data
    if not mdir or not os.path.exists(os.path.join(mdir, XML)):
        from huggingface_hub import hf_hub_download
        t = time.time()
        for f in (XML, XML.replace(".xml", ".bin")):
            path = hf_hub_download(REPO, f, local_dir=mdir or "ov_ngram")
        mdir = os.path.dirname(path)
        print(f"tải model n-gram {time.time() - t:.0f}s", flush=True)
    ngram = ov.Core().compile_model(os.path.join(mdir, XML), "CPU")
    ids, offs = np.load(os.path.join(data, "ids.npy")), np.load(os.path.join(data, "offsets.npy"))
    res = np.empty((offs[-1], 2048), dtype=np.float16)
    t = time.time()
    for a, b in zip(offs[:-1], offs[1:]):
        r = ngram({"input_ids": ids[a:b].astype(np.int64)[None], "ngram_history": np.full((1, 2), EOS, dtype=np.int64)})
        res[a:b] = r["ngram_embeddings"][0, :, 0, :]
    np.save(os.path.join(out, "ngram.npy"), res)
    print(f"{len(offs) - 1} đoạn, {offs[-1]} token, {time.time() - t:.0f}s → {out}/ngram.npy", flush=True)
