r"""Sinh câu trả lời tiếng Việt trên NPU theo nhiều cấu hình sampling, lưu records cho work\score_gen.py chấm.
Dùng: .venv\Scripts\python work\gen_eval.py <model_dir> <out.json> '<json {tên: {tham số GenerationConfig}}>' [--seeds 2] [--new 250]"""
import argparse
import json
import os

import openvino_genai as g

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SYSTEM = "You are a helpful assistant. Answer in the user's language."
QS = ["Truyện Kiều có những xung đột chính nào? Trả lời khoảng 150 chữ.",
      "Giải thích vì sao nên uống đủ nước mỗi ngày, viết thành một đoạn văn.",
      "Kể tóm tắt cuộc khởi nghĩa Hai Bà Trưng.",
      "Mình mất ngủ mấy hôm nay, cho mình vài lời khuyên.",
      "So sánh ưu nhược điểm của xe máy điện và xe máy xăng ở Việt Nam.",
      "Giải thích khái niệm đệ quy trong lập trình cho người mới học.",
      "Viết một đoạn văn ngắn tả cảnh mùa thu Hà Nội.",
      "Làm sao để quản lý chi tiêu cá nhân hiệu quả cho sinh viên?"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("model")
    ap.add_argument("out")
    ap.add_argument("cfgs")
    ap.add_argument("--seeds", type=int, default=2)
    ap.add_argument("--new", type=int, default=250)
    ap.add_argument("--system-file", help="system prompt dài (vd prompt opencode ~2K token) để đo đúng lúc dùng thật")
    a = ap.parse_args()
    system = open(a.system_file, encoding="utf-8").read() if a.system_file else SYSTEM
    p = g.LLMPipeline(a.model, "NPU", MAX_PROMPT_LEN=8192, MIN_RESPONSE_LEN=1024, CACHE_DIR=os.path.join(ROOT, ".npucache"),
                      NPUW_PARALLEL_COMPILE="YES", COMPILATION_NUM_THREADS=16)
    recs = []
    for name, kw in json.loads(a.cfgs).items():
        for q in QS:
            for seed in range(a.seeds):
                h = g.ChatHistory([{"role": "system", "content": system}, {"role": "user", "content": q}])
                h.set_extra_context({"enable_thinking": False})
                c = p.get_generation_config()
                c.max_new_tokens, c.rng_seed = a.new, seed
                for k, v in kw.items():
                    setattr(c, k, v)
                recs.append({"cfg": name, "q": q, "system": system, "seed": seed, "text": p.generate(h, c).texts[0]})
        print("xong", name, flush=True)
        json.dump(recs, open(a.out, "w", encoding="utf-8"), ensure_ascii=False, indent=1)


if __name__ == "__main__":
    main()
