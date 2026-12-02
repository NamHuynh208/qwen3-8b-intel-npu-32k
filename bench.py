r"""So tốc độ sinh token giữa các cấu hình. Dùng: .venv\Scripts\python bench.py [tên cấu hình ...]"""
import sys
import time

import openvino_genai as g

# Bản -npu: INT4 sym per-channel. Bản cũ (int4_asym group 128) compile NPU >15 phút, chỉ dùng cho CPU/GPU.
MAIN = "models/qwen3-8b-npu"
PROMPT = "Giải thích ngắn gọn cách hoạt động của NPU trong laptop, khoảng 200 từ. /no_think"
NPU = {"MAX_PROMPT_LEN": 4096, "MIN_RESPONSE_LEN": 512, "CACHE_DIR": ".npucache"}

CONFIGS = {
    "npu_default": lambda: (g.LLMPipeline(MAIN, "NPU"), {}),
    "npu_tuned": lambda: (g.LLMPipeline(MAIN, "NPU", **NPU, GENERATE_HINT="BEST_PERF"), {}),
    "gpu": lambda: (g.LLMPipeline("models/qwen3-8b", "GPU", CACHE_DIR=".gpucache"), {}),
}

for name in sys.argv[1:] or CONFIGS:
    try:
        t = time.time()
        pipe, extra = CONFIGS[name]()
        load = time.time() - t
        cfg = g.GenerationConfig(max_new_tokens=300, **extra)
        pipe.generate("Xin chào /no_think", g.GenerationConfig(max_new_tokens=8, **extra))  # warmup
        t = time.time()
        res = pipe.generate([PROMPT], cfg)
        dt = time.time() - t
        n = res.perf_metrics.get_num_generated_tokens()
        print(f"{name:20s} load {load:5.0f}s | {n} tok trong {dt:.1f}s = {n / dt:5.1f} tok/s | TTFT {res.perf_metrics.get_ttft().mean / 1000:.2f}s", flush=True)
        del pipe
    except Exception as e:
        print(f"{name:20s} LỖI: {str(e).splitlines()[0][:200]}", flush=True)
