"""Step 1：把 MVTec AD 原始数据整理成“对齐 ROI 数据集”。

输入  data/raw/mvtec/<category>/{train/good, test/<defect>, ground_truth/<defect>}
输出  data/roi/<category>/
        train/good/*.png          仅正常样本（PatchCore 只用这些）
        train/good/*_fg.png       前景掩码（过滤背景 patch）
        val/good/*.png            正常验证集，只用于标定阈值
        test/good|defect/*.png    测试集
        test/<defect>/*_mask.png  像素级真值（letterbox 对齐后）
        meta.csv

用法
    python scripts/01_prepare_roi.py --category metal_nut
"""
from __future__ import annotations

import argparse
import csv
import glob
import os
import sys

import cv2
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from ivad.utils import (  # noqa: E402
    ensure_dir, foreground_mask, imread, imread_gray, imwrite, letterbox,
    mask_to_bbox, set_seed,
)


def process_one(bgr: np.ndarray, gt: np.ndarray | None, size: int, margin: float):
    """裁剪 ROI -> letterbox，返回 (roi_bgr, roi_fg, roi_gt, bbox)。"""
    fg_full = foreground_mask(bgr)
    x0, y0, x1, y1 = mask_to_bbox(fg_full, margin=margin)
    crop = bgr[y0:y1 + 1, x0:x1 + 1]
    fg_crop = fg_full[y0:y1 + 1, x0:x1 + 1]
    gt_crop = gt[y0:y1 + 1, x0:x1 + 1] if gt is not None else None

    roi, meta = letterbox(crop, size)
    # letterbox 变换对掩码用最近邻，避免产生半像素
    def _lb_mask(m):
        h, w = m.shape[:2]
        nw, nh = max(1, int(round(w * meta["scale"]))), max(1, int(round(h * meta["scale"])))
        r = cv2.resize(m, (nw, nh), interpolation=cv2.INTER_NEAREST)
        out = np.zeros((size, size), np.uint8)
        out[meta["top"]:meta["top"] + nh, meta["left"]:meta["left"] + nw] = r
        return out

    roi_fg = _lb_mask(fg_crop * 255)
    roi_gt = _lb_mask(gt_crop * 255) if gt_crop is not None else None
    return roi, roi_fg, roi_gt, (x0, y0, x1, y1)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mvtec-root", default="data/raw/mvtec")
    ap.add_argument("--category", default="metal_nut")
    ap.add_argument("--out", default="data/roi")
    ap.add_argument("--size", type=int, default=256)
    ap.add_argument("--margin", type=float, default=0.08, help="ROI 外扩比例")
    ap.add_argument("--val-ratio", type=float, default=0.12, help="正常训练集中划给阈值标定的比例")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    set_seed(args.seed)

    src = os.path.join(args.mvtec_root, args.category)
    dst = os.path.join(args.out, args.category)
    if not os.path.isdir(src):
        raise SystemExit(f"找不到数据目录: {src}（先按 README 下载解压 MVTec AD）")

    rows = [["split", "label", "path", "src_path", "note"]]

    def save(split: str, lab: str, stem: str, bgr, gt, src_path):
        roi, roi_fg, roi_gt, _ = process_one(bgr, gt, args.size, args.margin)
        d = os.path.join(dst, split, lab)
        ensure_dir(d)
        imwrite(os.path.join(d, f"{stem}.png"), roi)
        imwrite(os.path.join(d, f"{stem}_fg.png"), roi_fg)
        if roi_gt is not None:
            imwrite(os.path.join(d, f"{stem}_mask.png"), roi_gt)
        rows.append([split, lab, os.path.join(split, lab, f"{stem}.png"), src_path, ""])

    # ---- 正常样本：train/good 拆 train + val
    normals = sorted(glob.glob(os.path.join(src, "train", "good", "*.png")))
    if not normals:
        raise SystemExit("train/good 为空，请检查解压结构")
    n_val = max(1, int(round(len(normals) * args.val_ratio)))
    idx = np.random.permutation(len(normals))
    val_ids = set(idx[:n_val].tolist())
    print(f"[{args.category}] 正常 {len(normals)} 张 -> train {len(normals) - n_val} / val {n_val}")
    for i, p in enumerate(normals):
        stem = os.path.splitext(os.path.basename(p))[0]
        split = "val" if i in val_ids else "train"
        save(split, "good", stem, imread(p), None, p)

    # ---- 测试集
    test_root = os.path.join(src, "test")
    for lab in sorted(os.listdir(test_root)):
        d = os.path.join(test_root, lab)
        if not os.path.isdir(d):
            continue
        for p in sorted(glob.glob(os.path.join(d, "*.png"))):
            stem = os.path.splitext(os.path.basename(p))[0]
            gt = None
            if lab != "good":
                gp = os.path.join(src, "ground_truth", lab, f"{stem}_mask.png")
                if os.path.exists(gp):
                    gt = (imread_gray(gp) > 0).astype(np.uint8)
            save("test", lab, stem, imread(p), gt, p)

    with open(os.path.join(dst, "meta.csv"), "w", newline="", encoding="utf-8") as f:
        csv.writer(f).writerows(rows)
    n_test = sum(1 for r in rows if r[0] == "test")
    print(f"完成：{dst}（test {n_test} 张）")


if __name__ == "__main__":
    main()
