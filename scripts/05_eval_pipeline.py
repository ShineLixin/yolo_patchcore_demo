"""Step 5：端到端评估 —— YOLO 定位 -> 对齐裁剪 -> PatchCore 判异 -> 漏检/过杀

用法
    # 完整链路
    python scripts/05_eval_pipeline.py --category metal_nut \
        --yolo runs/det/segment_yolo26s-seg/weights/best.pt

    # 消融：不用 YOLO，直接对整张复杂背景图打分
    python scripts/05_eval_pipeline.py --category metal_nut --no-yolo --tag no_yolo

输出 runs/eval/<category>_<tag>/
    metrics.json   汇总指标（含分缺陷类型漏检率）
    per_image.csv  逐图明细
    curves.png     ROC + 分数分布 + 过杀/漏检权衡曲线
"""
from __future__ import annotations

import argparse
import csv
import gc
import json
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from ivad.metrics import (  # noqa: E402
    det_curve, image_auroc, image_level_metrics, pixel_auroc, pro_aupro, threshold_at_fpr,
)
from ivad.pipeline import IVADPipeline  # noqa: E402
from ivad.utils import ensure_dir, imread, imread_gray, save_json  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--category", default="metal_nut")
    ap.add_argument("--det-root", default="data/det")
    ap.add_argument("--bank", default=None)
    ap.add_argument("--thr", default=None)
    ap.add_argument("--yolo", default=None, help="best.pt 路径；给了才走 YOLO 裁剪")
    ap.add_argument("--no-yolo", action="store_true", help="消融：整图直接送 PatchCore")
    ap.add_argument("--whole-if-empty", action="store_true", help="YOLO 没检到任何工件时用整图兜底")
    ap.add_argument("--split", default="test")
    ap.add_argument("--size", type=int, default=256)
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--conf", type=float, default=0.25)
    ap.add_argument("--margin", type=float, default=0.06)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--out", default="runs/eval")
    ap.add_argument("--tag", default="full")
    ap.add_argument("--limit", type=int, default=0)
    args = ap.parse_args()

    thr_data = {}
    tf = args.thr
    if tf is None:
        sys_tf = os.path.join("runs", f"thr_{args.category}_system.json")
        tf = sys_tf if os.path.exists(sys_tf) else os.path.join("runs", f"thr_{args.category}.json")
    if os.path.exists(tf):
        with open(tf, encoding="utf-8") as f:
            thr_data = json.load(f)
    bp = args.bank or os.path.join("runs", f"bank_{args.category}.npz")
    thr = float(thr_data.get("thr", 1.0))

    pipe = IVADPipeline(bp, thr, None if args.no_yolo else args.yolo,
                        size=args.size, imgsz=args.imgsz, conf=args.conf,
                        margin=args.margin, device=args.device)
    print(f"记忆库 {tuple(pipe.pc.bank.shape)}，阈值 {thr:.4f}，YOLO={'on' if pipe.yolo else 'off'}")

    img_dir = os.path.join(args.det_root, "images", args.split)
    mask_dir = os.path.join(args.det_root, "masks", args.split)
    files = sorted(f for f in os.listdir(img_dir) if f.lower().endswith((".jpg", ".png")))
    if args.limit:
        files = files[: args.limit]

    dtypes = {}
    sc_path = os.path.join(args.det_root, "scenes.csv")
    if os.path.exists(sc_path):
        with open(sc_path, encoding="utf-8") as f:
            for r in csv.DictReader(f):
                dtypes[r["file"]] = r.get("defect_type", "")

    scores, y_true, maps, gts, rows = [], [], [], [], []
    n_empty, t_total = 0, 0.0

    for i, fn in enumerate(files):
        bgr = imread(os.path.join(img_dir, fn))
        h, w = bgr.shape[:2]
        mp = os.path.join(mask_dir, os.path.splitext(fn)[0] + ".png")
        gt = (imread_gray(mp) > 0).astype(np.uint8) if os.path.exists(mp) else np.zeros((h, w), np.uint8)

        t0 = time.time()
        res = pipe.predict(bgr, whole_image_if_empty=args.whole_if_empty or args.no_yolo)
        t_total += time.time() - t0
        if res["n_obj"] == 0:
            n_empty += 1

        scores.append(res["score"])
        y_true.append(int(gt.sum() > 0))
        maps.append(res["anomaly_map"])
        gts.append(gt)
        rows.append([fn, int(gt.sum() > 0), round(res["score"], 6),
                     int(res["pred_ng"]), res["n_obj"], dtypes.get(fn, "")])
        if (i + 1) % 20 == 0:
            gc.collect()
            print(f"  {i + 1}/{len(files)}")

    scores, y_true = np.asarray(scores), np.asarray(y_true)
    m = image_level_metrics(y_true, scores, thr)
    m["image_auroc"] = image_auroc(y_true, scores)
    m["pixel_auroc"] = pixel_auroc(maps, gts)
    m.update(pro_aupro(maps, gts, y_true))
    m["n_images"] = len(files)
    m["n_empty_detection"] = n_empty
    m["ms_per_image"] = t_total / max(1, len(files)) * 1000
    m["fps"] = 1000.0 / m["ms_per_image"] if m["ms_per_image"] else float("nan")
    m["det_recall_pos"] = float(np.mean([r[4] > 0 for r in rows if r[1] == 1])) \
        if (y_true == 1).any() else float("nan")
    m["det_precision"] = float(np.mean([r[4] > 0 for r in rows if r[1] == 0])) \
        if (y_true == 0).any() else float("nan")
    # 仅看曲线：给定过杀率反解阈值后的漏检率（不作上线阈值，上线阈必须来自 val）
    # 注意样本量：良品只有 N 张时，低于 1/N 的过杀率在统计上不可分辨
    m["miss_rate_at_overkill"] = {
        f"{p}%": round(float(np.mean(scores[y_true == 1] <
                                   threshold_at_fpr(y_true, scores, p / 100.0))), 4)
        if (y_true == 1).any() else float("nan")
        for p in (1, 2, 5, 10)
    }

    by_type = {}
    for fn, yd, sc, pr, _, dt in rows:
        if yd != 1:
            continue
        s = by_type.setdefault(dt or "unknown", [0, 0])
        s[0] += 1
        s[1] += int(pr == 0)
    m["miss_rate_by_defect"] = {k: round(v[1] / v[0], 4) for k, v in by_type.items()}
    m["n_by_defect"] = {k: v[0] for k, v in by_type.items()}

    out_dir = os.path.join(args.out, f"{args.category}_{args.tag}")
    ensure_dir(out_dir)
    save_json(os.path.join(out_dir, "metrics.json"), m)
    with open(os.path.join(out_dir, "per_image.csv"), "w", newline="", encoding="utf-8") as f:
        wr = csv.writer(f)
        wr.writerow(["file", "has_defect", "score", "pred_ng", "n_obj", "defect_type"])
        wr.writerows(rows)
    _plot(scores, y_true, thr, os.path.join(out_dir, "curves.png"))

    keys = ["n_images", "n_pos", "n_neg", "tp", "fp", "tn", "fn", "miss_rate", "overkill_rate",
            "precision", "recall", "f1", "image_auroc", "pixel_auroc", "aupro",
            "det_recall_pos", "det_precision",
            "n_empty_detection", "ms_per_image", "fps"]
    print("\n=== 评估结果 ===")
    for k in keys:
        v = m.get(k)
        print(f"  {k:28s} {round(v, 4) if isinstance(v, float) else v}")
    print(f"  按缺陷类型漏检率: {m['miss_rate_by_defect']}")
    print(f"  过杀率-漏检率权衡: {m['miss_rate_at_overkill']}")
    print(f"\n已保存: {out_dir}")


def _plot(scores, y_true, thr, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from sklearn.metrics import roc_curve

    fig, axes = plt.subplots(1, 3, figsize=(15, 4.2))
    if y_true.min() != y_true.max():
        fpr, tpr, _ = roc_curve(y_true, scores)
        axes[0].plot(fpr, tpr, lw=2)
        axes[0].set_xlabel("Over-kill rate (FPR)")
        axes[0].set_ylabel("Defect recall (TPR)")
        axes[0].set_title("Image-level ROC")
        axes[0].grid(alpha=0.3)

    axes[1].hist(scores[y_true == 0], bins=30, alpha=0.65, label="good", color="#4C78A8")
    if (y_true == 1).any():
        axes[1].hist(scores[y_true == 1], bins=30, alpha=0.65, label="defect", color="#E45756")
    axes[1].axvline(thr, ls="--", c="k", label=f"thr={thr:.3f}")
    axes[1].set_yscale("log")
    axes[1].set_xlabel("anomaly score")
    axes[1].set_title("Score distribution")
    axes[1].legend()

    if y_true.min() != y_true.max():
        t, fpr, fnr = det_curve(y_true, scores)
        axes[2].plot(fpr * 100, fnr * 100, lw=2)
        axes[2].set_xlabel("Over-kill rate (%)")
        axes[2].set_ylabel("Miss rate (%)")
        axes[2].set_title("Miss vs Over-kill")
        axes[2].grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(path, dpi=140)
    plt.close(fig)


if __name__ == "__main__":
    main()
