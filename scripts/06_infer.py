"""Step 6：单图/整个目录的推理 Demo，输出标注图与 JSON 结果。

用法
    python scripts/06_infer.py --category metal_nut --source samples/ \
        --yolo runs/det/segment_yolo26s-seg/weights/best.pt --save runs/demo
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from ivad.pipeline import IVADPipeline  # noqa: E402
from ivad.utils import ensure_dir, imread, imwrite, save_json  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--category", default="metal_nut")
    ap.add_argument("--source", required=True, help="单张图片或目录")
    ap.add_argument("--yolo", default=None)
    ap.add_argument("--no-yolo", action="store_true")
    ap.add_argument("--bank", default=None)
    ap.add_argument("--thr", default=None)
    ap.add_argument("--size", type=int, default=256)
    ap.add_argument("--conf", type=float, default=0.25)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--save", default="runs/demo")
    args = ap.parse_args()

    if args.bank and args.thr:
        with open(args.thr, encoding="utf-8") as f:
            thr = json.load(f)["thr"]
        pipe = IVADPipeline(args.bank, thr, None if args.no_yolo else args.yolo,
                            size=args.size, conf=args.conf, device=args.device)
    else:
        pipe = IVADPipeline.from_category(
            args.category, None if args.no_yolo else args.yolo,
            size=args.size, conf=args.conf, device=args.device)

    paths = [args.source] if os.path.isfile(args.source) else sorted(
        p for p in glob.glob(os.path.join(args.source, "*"))
        if p.lower().endswith((".jpg", ".jpeg", ".png", ".bmp")))
    ensure_dir(args.save)
    summary = []
    for p in paths:
        bgr = imread(p)
        res = pipe.predict(bgr, whole_image_if_empty=True)
        vis = pipe.render(bgr, res)
        stem = os.path.splitext(os.path.basename(p))[0]
        imwrite(os.path.join(args.save, f"{stem}_pred.png"), vis)
        item = {k: v for k, v in res.items() if k != "anomaly_map"}
        summary.append({"file": os.path.basename(p), **item})
        print(f"{os.path.basename(p):40s} {'NG' if res['pred_ng'] else 'OK'}  "
              f"score={res['score']:.4f}  n_obj={res['n_obj']}")
    save_json(os.path.join(args.save, "results.json"), summary)
    print(f"结果已保存到 {args.save}/")


if __name__ == "__main__":
    main()
