"""生成一份“假 MVTec AD”目录，用于在没有真实数据集时验证全流程脚本。

结构与 MVTec AD 完全一致：
    <out>/train/good/*.png
    <out>/test/good/*.png  <out>/test/<defect>/*.png
    <out>/ground_truth/<defect>/*_mask.png

    python tests/make_fake_dataset.py --out tmp/fake_mvtec/metal_nut
"""
from __future__ import annotations

import argparse
import os

import cv2
import numpy as np

import sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src"))
from ivad.utils import imwrite, set_seed  # noqa: E402


def make_part(rng, defect=None, size=512):
    img = np.full((size, size, 3), 66, np.uint8)
    r = int(size * 0.34)
    cx = size // 2 + int(rng.integers(-8, 9))
    cy = size // 2 + int(rng.integers(-8, 9))
    val = int(rng.integers(180, 205))
    # 六角形垫片
    pts = []
    for k in range(6):
        a = np.pi / 3 * k + rng.uniform(-0.03, 0.03)
        pts.append([int(cx + r * np.cos(a)), int(cy + r * np.sin(a))])
    cv2.fillPoly(img, [np.array(pts, np.int32)], (val, val, val + 6))
    cv2.circle(img, (cx, cy), int(r * 0.38), (52, 52, 52), -1)
    cv2.polylines(img, [np.array(pts, np.int32)], True, (238, 238, 240), 3)
    img = np.clip(img.astype(np.int16) + rng.normal(0, 4, img.shape), 0, 255).astype(np.uint8)

    gt = np.zeros((size, size), np.uint8)
    if defect == "scratch":
        a = rng.uniform(0, 2 * np.pi)
        p1 = (int(cx + r * 0.55 * np.cos(a) - 20 * np.sin(a)), int(cy + r * 0.55 * np.sin(a) + 20 * np.cos(a)))
        p2 = (int(cx + r * 0.95 * np.cos(a) + 12 * np.sin(a)), int(cy + r * 0.95 * np.sin(a) - 12 * np.cos(a)))
        cv2.line(img, p1, p2, (70, 66, 64), 10)
        cv2.line(gt, p1, p2, 255, 12)
    elif defect == "dent":
        cx2 = int(cx + r * 0.75 * np.cos(rng.uniform(0, 6.28)))
        cy2 = int(cy + r * 0.75 * np.sin(rng.uniform(0, 6.28)))
        cv2.circle(img, (cx2, cy2), 26, (98, 96, 93), -1)
        cv2.circle(gt, (cx2, cy2), 28, 255, -1)
    elif defect == "stain":
        x0 = int(cx - r * 0.5)
        y0 = int(cy - r * 0.1)
        pts2 = np.array([[x0, y0], [x0 + 70, y0 + 10], [x0 + 55, y0 + 60], [x0 + 5, y0 + 45]], np.int32)
        cv2.fillPoly(img, [pts2], (128, 120, 112))
        cv2.fillPoly(gt, [pts2], 255)
    return img, gt


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="tmp/fake_mvtec/metal_nut")
    ap.add_argument("--n-train", type=int, default=48)
    ap.add_argument("--n-test-good", type=int, default=12)
    ap.add_argument("--n-test-bad", type=int, default=12, help="每种缺陷的测试张数")
    ap.add_argument("--seed", type=int, default=1)
    args = ap.parse_args()
    set_seed(args.seed)
    rng = np.random.default_rng(args.seed)

    os.makedirs(os.path.join(args.out, "train", "good"), exist_ok=True)
    for i in range(args.n_train):
        img, _ = make_part(rng)
        imwrite(os.path.join(args.out, "train", "good", f"{i:03d}.png"), img)

    os.makedirs(os.path.join(args.out, "test", "good"), exist_ok=True)
    for i in range(args.n_test_good):
        img, _ = make_part(rng)
        imwrite(os.path.join(args.out, "test", "good", f"{i:03d}.png"), img)

    for lab in ("scratch", "dent", "stain"):
        os.makedirs(os.path.join(args.out, "test", lab), exist_ok=True)
        os.makedirs(os.path.join(args.out, "ground_truth", lab), exist_ok=True)
        for i in range(args.n_test_bad):
            img, gt = make_part(rng, defect=lab)
            imwrite(os.path.join(args.out, "test", lab, f"{i:03d}.png"), img)
            imwrite(os.path.join(args.out, "ground_truth", lab, f"{i:03d}_mask.png"), gt)
    print(f"假 MVTec 数据集已生成: {args.out}")


if __name__ == "__main__":
    main()
