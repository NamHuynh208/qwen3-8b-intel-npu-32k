"""Đo Qwen4-35B-A3B int4 trên OpenVINO GenAI nightly (GPU; bảng n-gram tự chạy trên CPU).
Canh RAM: RAM trống < 1.5 GB thì tự thoát ngay (tránh treo máy). Dùng:
  .venv-ovnightly/Scripts/python work/ov_qwen4_bench.py [mtp_tokens=0] [offload_%=0]
  offload_%: OFFLOAD_RATIO, % expert MoE để ngoài GPU, nạp khi cần qua LRU (bớt RAM, đổi lấy tốc độ)"""
import os
import sys
import threading
import time

import psutil

MODEL = os.environ.get("QWEN_MODEL", "models/qwen4-35b-a3b-ov")
MTP = int(sys.argv[1]) if len(sys.argv) > 1 else 0
OFFLOAD = int(sys.argv[2]) if len(sys.argv) > 2 else 0
PROMPTS = ["Viết hàm Python parse_duration('1h30m15s') trả về số giây, kèm 3 test assert.",
           "Write a TypeScript debounce function with cancel() and flush(), with a short usage example.",
           "Giải thích ngắn gọn khác biệt giữa process và thread, rồi viết ví dụ Python dùng ThreadPoolExecutor tải 5 URL."]
low = [99.0]


def watchdog():
    while True:
        a = psutil.virtual_memory().available / 2**30
        low[0] = min(low[0], a)
        if a < 1.5:
            print(f"\nRAM trống chỉ còn {a:.1f} GB → dừng để không treo máy", flush=True)
            os._exit(3)
        time.sleep(0.3)


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    import openvino_genai as g
    threading.Thread(target=watchdog, daemon=True).start()
    print(f"RAM trống lúc đầu {psutil.virtual_memory().available / 2**30:.1f} GB", flush=True)
    sched = g.SchedulerConfig()
    sched.enable_prefix_caching = True
    sched.cache_size = 2  # GB KV cache
    opts = {"scheduler_config": sched}  # không CACHE_DIR: lần đầu xuất blob 18GB giữ thêm 1 bản trong RAM → hết RAM
    if OFFLOAD:
        opts["DEVICE_PROPERTIES"] = {"GPU": {"OFFLOAD_RATIO": OFFLOAD}}  # chỉ GPU: model n-gram chạy CPU không nhận property này
    if MTP:
        opts["draft_model"] = g.draft_model(MODEL, "GPU")
    t = time.time()
    pipe = g.VLMPipeline(MODEL, "GPU", **opts)
    print(f"nạp xong {time.time() - t:.0f}s, RAM trống {psutil.virtual_memory().available / 2**30:.1f} GB, thấp nhất {low[0]:.1f}", flush=True)
    cfg = g.GenerationConfig()
    cfg.max_new_tokens = 400
    cfg.do_sample = False
    if MTP:
        cfg.num_assistant_tokens = MTP
        cfg.assistant_confidence_threshold = 0.0
    for i, p in enumerate(["hi"] + PROMPTS):
        h = g.ChatHistory([{"role": "user", "content": p}])
        h.set_extra_context({"enable_thinking": False})
        t = time.time()
        r = pipe.generate(h, generation_config=cfg)
        dt = time.time() - t
        m = r.perf_metrics
        n = m.get_num_generated_tokens()
        if i:  # bỏ lượt khởi động
            print(f"[{i}] {n} token, private {psutil.Process().memory_info().private / 2**30:.1f} GB, {n / dt:.1f} tok/s (đồng hồ), TTFT {m.get_ttft().mean / 1000:.2f}s, "
                  f"RAM thấp nhất {low[0]:.1f} GB | {r.texts[0][:80]!r}", flush=True)
