"""Nạp riêng một model con của Qwen4 OpenVINO, in RAM trống thấp nhất + private của tiến trình. Dừng nếu RAM trống < 1.5 GB.
Dùng: .venv-ovnightly/Scripts/python work/ov_mem_probe.py <ngram|language> <CPU|GPU> [KEY=VALUE ...]"""
import os
import sys
import threading
import time

import psutil

M = {"ngram": "openvino_ngram_embeddings_model.xml", "language": "openvino_language_model.xml"}
low = [99.0]
me = psutil.Process()


def watchdog():
    while True:
        a = psutil.virtual_memory().available / 2**30
        low[0] = min(low[0], a)
        if a < 1.5:
            print(f"DỪNG: RAM trống {a:.1f} GB, private {me.memory_info().private / 2**30:.1f} GB", flush=True)
            os._exit(3)
        time.sleep(0.2)


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    import openvino as ov
    which, dev = sys.argv[1], sys.argv[2]
    props = dict(kv.split("=", 1) for kv in sys.argv[3:])
    threading.Thread(target=watchdog, daemon=True).start()
    core = ov.Core()
    t = time.time()
    m = core.read_model(f"models/qwen4-35b-a3b-ov/{M[which]}")
    print(f"read_model {time.time() - t:.0f}s: private {me.memory_info().private / 2**30:.1f} GB, RAM trống {psutil.virtual_memory().available / 2**30:.1f}", flush=True)
    c = core.compile_model(m, dev, props)
    del m
    time.sleep(2)
    print(f"compile {which} trên {dev} {time.time() - t:.0f}s: private {me.memory_info().private / 2**30:.1f} GB, "
          f"RAM trống {psutil.virtual_memory().available / 2**30:.1f}, thấp nhất {low[0]:.1f}", flush=True)
