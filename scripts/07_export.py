"""Step 7：导出与节拍测试（面试时最能体现工程落地的一步）。

用法
    python scripts/07_export.py --category metal_nut \
        --yolo runs/det/segment_yolo26s-seg/weights/best.pt --format onnx

说明
    YOLO 可以整模型导出 ONNX / TensorRT；
    PatchCore 的瓶颈是 faiss 最近邻检索，主干（WRN50-2）可以导出 ONNX，
    检索部分留在 C++/faiss 里，或用 TensorRT + 自写 top-k 融合。
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from ivad.patchcore import PatchCore, PatchCoreConfig  # noqa: E402
from ivad.utils import imread, letterbox  # noqa: E402


def bench(fn, warmup=5, iters=20):
    for _ in range(warmup):
        fn()
    if str(getattr(fn, "__self__", "")).find("cuda") >= 0:
        import torch
        torch.cuda.synchronize()
    t0 = time.time()
    for _ in range(iters):
        fn()
    return (time.time() - t0) / iters * 1000


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--category", default="metal_nut")
    ap.add_argument("--yolo", default=None)
    ap.add_argument("--format", default="onnx", choices=["onnx", "engine", "torchscript"])
    ap.add_argument("--size", type=int, default=256)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--runs", default="runs", help="bank/thr 所在目录")
    ap.add_argument("--out", default="runs/deploy")
    args = ap.parse_args()

    os.makedirs(args.out, exist_ok=True)
    report = {}

    # ---- YOLO 导出
    if args.yolo:
        from ultralytics import YOLO
        m = YOLO(args.yolo)
        path = m.export(format=args.format, imgsz=640, half=True, device=args.device)
        report["yolo_export"] = str(path)
        print(f"YOLO 已导出: {path}")

    # ---- PatchCore 推理耗时拆分
    model = PatchCore(PatchCoreConfig(input_size=args.size),
                      device="cpu" if args.device == "cpu" else args.device)
    model.load(os.path.join(args.runs, f"bank_{args.category}.npz"))
    rng = np.random.default_rng(0)
    dummy = (rng.random((1, args.size, args.size, 3)) * 255).astype(np.uint8)
    fgm = np.full((1, args.size, args.size), 255, np.uint8)

    ms = bench(lambda: model.predict(dummy, fgm), iters=10)
    report["patchcore_ms_per_object"] = round(ms, 2)
    report["bank_size"] = int(model.bank.shape[0])
    report["feat_dim"] = int(model.bank.shape[1])
    report["device"] = str(model.device)

    print(json.dumps(report, ensure_ascii=False, indent=2))
    with open(os.path.join(args.out, "bench.json"), "w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)


if __name__ == "__main__":
    main()
