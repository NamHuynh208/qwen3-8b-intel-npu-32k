r"""Vá RoPE cho NPU. Export bằng transformers 5.x: NPUW không nhận ra mẫu RoPE nên tính góc pos*inv_freq bằng FP16 trên NPU
→ từ token thứ 2048 vị trí bị làm tròn (2049≈2050), model đọc sai chữ số/chữ liền nhau khi prompt dài (opencode ~2K+).
(Bản Intel export bằng transformers 4.57 thì NPUW tự cache RoPE nên không bị.)
Cách vá: thay Sin/Cos của rotary_emb bằng Gather từ bảng cos/sin tính sẵn (float64 → fp16) theo position_ids.
Dùng: .venv\Scripts\python work\fix_rope.py <model_dir> [...]   (export_ov.py tự gọi sau khi export)"""
import gc
import json
import os
import sys

import numpy as np
import openvino as ov
import openvino.opset13 as op


def _patch(d, xml, tmp):
    m = ov.Core().read_model(xml)
    trig = [n for n in m.get_ordered_ops() if n.get_type_name() in ("Sin", "Cos") and "rotary_emb" in n.get_friendly_name()]
    if not trig:
        return 0
    pos = next(p for p in m.get_parameters() if p.get_friendly_name() == "position_ids")
    # Cos/Sin ← Concat(t, t) ← Transpose ← MatMul(inv_freq [1,64,1] (có thể qua Broadcast), position_ids [B,1,S])
    cat = trig[0].input_value(0).get_node()
    halves = {cat.input_value(i).get_node().get_friendly_name() for i in range(cat.get_input_size())}
    assert cat.get_type_name() == "Concat" and len(halves) == 1, "RoPE không phải dạng cat(freqs, freqs)"
    src = cat.input_value(0).get_node().input_value(0).get_node().input_value(0).get_node()
    if src.get_type_name() == "Broadcast":
        src = src.input_value(0).get_node()
    inv = src.get_data().reshape(-1).astype(np.float64)
    max_pos = json.load(open(os.path.join(d, "config.json")))["max_position_embeddings"]
    f = np.arange(max_pos, dtype=np.float64)[:, None] * inv[None, :]
    emb = np.concatenate([f, f], -1)
    idx = op.convert(pos, ov.Type.i32)
    for n in trig:
        tab = (np.cos if n.get_type_name() == "Cos" else np.sin)(emb).astype(np.float16)
        g = op.gather(op.convert(op.constant(tab), ov.Type.f32), idx, op.constant(0, ov.Type.i32))
        n.output(0).replace(g.output(0))
    ov.save_model(m, tmp, compress_to_fp16=False)
    return len(trig)


def fix_rope(d):
    xml, tmp = os.path.join(d, "openvino_model.xml"), os.path.join(d, "openvino_model.tmp.xml")
    n = _patch(d, xml, tmp)
    if n:
        gc.collect()  # mọi node đã ra khỏi scope → nhả mmap .bin cũ (Windows không cho ghi đè file đang map)
        os.replace(tmp[:-4] + ".bin", xml[:-4] + ".bin")
        os.replace(tmp, xml)
    m = ov.Core().read_model(xml)
    assert not any(x.get_type_name() in ("Sin", "Cos") for x in m.get_ordered_ops()), "còn Sin/Cos chưa vá"
    print(f"{d}: thay {n} Sin/Cos bằng bảng" if n else f"{d}: đã vá, bỏ qua", flush=True)


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    for d in sys.argv[1:]:
        fix_rope(d)
