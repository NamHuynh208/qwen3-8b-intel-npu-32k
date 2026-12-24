"""Cắt expert ít dùng khỏi language model OpenVINO của Qwen4-35B-A3B → model nhẹ hơn (ít RAM), tốc độ gần như giữ nguyên.
Mỗi lớp giữ K expert điểm cao nhất (theo expert_stats.json đếm trên Kaggle, work/kaggle_expert_count.py):
cắt hằng số expert [256,...] (u4 + scale + zero_point) và router mlp.gate [256,...] theo trục 0, sửa hằng hình dạng 256 → K.
Router: softmax → top-8 → chia tổng top-8 (norm_topk_prob) nên bỏ expert không làm lệch trọng số giữa các expert còn lại.
Các file khác (tokenizer, n-gram 20.8GB, mtp...) tạo hard link sang thư mục mới (không tốn đĩa).
Dùng: .venv-ovnightly/Scripts/python work/prune_ir.py <expert_stats.json> <K=192> <thư_mục_ra> [reap|count|wsum]"""
import json
import os
import re
import sys

import numpy as np

SRC = "models/qwen4-35b-a3b-ov"
LM = "openvino_language_model"
E = 256


def keep_sets(stats_path, k, score):
    layers = json.load(open(stats_path))["layers"]
    assert len(layers) == 40, f"thiếu lớp: có {len(layers)}"
    return {int(L): np.sort(np.argsort(-np.array(v[score]), kind="stable")[:k]) for L, v in layers.items()}


def shape_size(c):
    return int(np.prod(list(c.get_output_shape(0)))) if list(c.get_output_shape(0)) else 1


def slice_const(c, keep, ov):
    """Hằng số [256, ...] (mọi kiểu, kể cả u4 nén 2 giá trị/byte) → [K, ...] giữ hàng keep."""
    shape = list(c.get_output_shape(0))
    t = ov.Tensor(c.get_element_type(), ov.Shape([len(keep)] + shape[1:]))
    src = np.frombuffer(c.get_tensor_view().data.tobytes(), dtype=np.uint8) if c.get_element_type() == ov.Type.u4 else None
    if src is not None:  # u4: mỗi expert là một khối byte liền nhau (số phần tử trong 1 expert luôn chẵn)
        per = src.size // E
        assert per * E == src.size
        np.copyto(t.data.reshape(-1), src.reshape(E, per)[keep].reshape(-1))
    else:
        np.copyto(t.data, c.get_data()[keep])
    return ov.op.Constant(t)


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    import openvino as ov
    stats, K, out = sys.argv[1], int(sys.argv[2]), sys.argv[3]
    score = sys.argv[4] if len(sys.argv) > 4 else "reap"
    keep = keep_sets(stats, K, score)
    m = ov.Core().read_model(f"{SRC}/{LM}.xml")
    MOE = re.compile(r"layers\.(\d+)\.mlp\.(experts|gate)\b")
    consts = [n for n in m.get_ops() if n.get_type_name() == "Constant"]
    users = lambda n: [i.get_node() for o in n.outputs() for i in o.get_target_inputs()]
    n_slice = n_shape = 0
    region = set()  # tên nội bộ (get_name, duy nhất) — không dùng id() vì đối tượng bọc node là tạm thời, id bị tái dùng. Op thuộc khối MoE: có tên MoE, hoặc nằm ≤5 bước sau trọng số expert (Convert→Subtract→Multiply→Reshape→MatMul)
    for c in consts:
        mt = MOE.search(c.get_friendly_name())
        shape = list(c.get_output_shape(0))
        if not (mt and len(shape) >= 2 and shape[0] == E):
            continue
        front = [c]
        for _ in range(5):
            front = [u for n in front for u in users(n)]
            region.update(u.get_name() for u in front)
        new = slice_const(c, keep[int(mt.group(1))], ov)  # trọng số expert / router: cắt theo trục 0
        new.set_friendly_name(c.get_friendly_name())
        c.output(0).replace(new.output(0))
        n_slice += 1
    region.update(n.get_name() for n in m.get_ops() if MOE.search(n.get_friendly_name()))
    for c in consts:  # hằng hình dạng chứa 256 (số expert) dùng trong khối MoE: Reshape/Broadcast/Tile/Concat
        if c.get_element_type() not in (ov.Type.i64, ov.Type.i32) or c.get_output_size() != 1 or shape_size(c) > 8:
            continue
        d = c.get_data()
        if E not in d.reshape(-1).tolist() or not any(u.get_name() in region for u in users(c)):
            continue
        d = d.copy()
        d[d == E] = K
        new = ov.op.Constant(d)
        new.set_friendly_name(c.get_friendly_name() + "_pruned")
        for i in list(c.output(0).get_target_inputs()):  # chỉ nối lại cho op trong khối MoE: hằng có thể dùng chung (vd head_dim 256 của KV)
            if i.get_node().get_name() in region:
                i.replace_source_output(new.output(0))
        n_shape += 1
    print(f"cắt {n_slice} hằng trọng số, sửa {n_shape} hằng hình dạng (mong đợi 40 lớp × 12 = 480: router + gate/up/down, mỗi cái trọng số + scale + zero_point)", flush=True)
    assert n_slice == 40 * 12, "số hằng trọng số cắt được không đúng → cấu trúc IR khác dự kiến"
    m.validate_nodes_and_infer_types()
    os.makedirs(out, exist_ok=True)
    ov.save_model(m, f"{out}/{LM}.xml", compress_to_fp16=False)
    for f in os.listdir(SRC):  # các file còn lại: hard link (cùng ổ D:, không tốn chỗ)
        if not f.startswith(LM) and os.path.isfile(f"{SRC}/{f}") and not os.path.exists(f"{out}/{f}"):
            os.link(f"{SRC}/{f}", f"{out}/{f}")
    json.dump({"K": K, "score": score, "stats": os.path.abspath(stats), "keep": {L: v.tolist() for L, v in keep.items()}},
              open(f"{out}/pruned_experts.json", "w"))
    print(f"xong → {out} ({os.path.getsize(f'{out}/{LM}.bin') / 2**30:.2f} GB, gốc {os.path.getsize(f'{SRC}/{LM}.bin') / 2**30:.2f} GB)")
