"""冒烟测试：不需要任何数据集下载，用合成工件验证算法与指标实现。

    python tests/smoke_test.py
"""
from __future__ import annotations

import os
import shutil
import sys

import cv2
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))

from ivad.data import load_roi  # noqa: E402
from ivad.metrics import (  # noqa: E402
    image_auroc, image_level_metrics, pixel_auroc, pro_aupro, rule_of_three,
)
from ivad.patchcore import PatchCore, PatchCoreConfig  # noqa: E402
from ivad.utils import imwrite, set_seed  # noqa: E402


def make_part(rng, defect: bool, size: int = 256):
    """合成一个“金属垫片”：亮盘 + 中心孔 + 轻微位置/亮度抖动；缺陷 = 暗划痕。"""
    img = np.full((size, size, 3), 72, np.uint8)
    cx = size // 2 + int(rng.integers(-5, 6))
    cy = size // 2 + int(rng.integers(-5, 6))
    base = int(rng.integers(195, 215))
    cv2.circle(img, (cx, cy), 96, (base, base, base + 5), -1)
    cv2.circle(img, (cx, cy), 32, (58, 58, 58), -1)
    cv2.circle(img, (cx, cy), 96, (235, 235, 240), 3)
    img = np.clip(img.astype(np.int16) + rng.integers(-6, 7, img.shape), 0, 255).astype(np.uint8)

    fg = np.zeros((size, size), np.uint8)
    cv2.circle(fg, (cx, cy), 98, 255, -1)

    gt = np.zeros((size, size), np.uint8)
    if defect:
        ang = rng.uniform(0, np.pi)
        p1 = (int(cx + 55 * np.cos(ang) - 18 * np.sin(ang)), int(cy + 55 * np.sin(ang) + 18 * np.cos(ang)))
        p2 = (int(cx + 88 * np.cos(ang) + 10 * np.sin(ang)), int(cy + 88 * np.sin(ang) - 10 * np.cos(ang)))
        cv2.line(img, p1, p2, (95, 90, 88), 4)
        cv2.line(gt, p1, p2, 255, 5)
    return img, fg, gt


def build_dataset(root: str, seed: int = 0):
    set_seed(seed)
    rng = np.random.default_rng(seed)
    if os.path.isdir(root):
        shutil.rmtree(root)
    plan = {"train/good": (40, 0.0), "val/good": (12, 0.0),
            "test/good": (15, 0.0), "test/scratch": (15, 1.0)}
    for rel, (n, p_def) in plan.items():
        os.makedirs(os.path.join(root, rel), exist_ok=True)
        for i in range(n):
            img, fg, gt = make_part(rng, defect=bool(p_def))
            s = os.path.join(root, rel, f"{i:03d}.png")
            imwrite(s, img)
            imwrite(s.replace(".png", "_fg.png"), fg)
            if p_def:
                imwrite(s.replace(".png", "_mask.png"), gt)


def main() -> None:
    tmp = os.path.join(ROOT, "tmp", "selftest_roi")
    build_dataset(tmp)
    print(f"[1/4] 合成数据集就绪: {tmp}")

    imgs, fgs, _, _ = load_roi(tmp, "train")
    vimgs, vfgs, _, _ = load_roi(tmp, "val")
    timgs, tfgs, tmasks, tstems = load_roi(tmp, "test")
    print(f"[2/4] 读取 train={len(imgs)} val={len(vimgs)} test={len(timgs)}")

    cfg = PatchCoreConfig(input_size=256, coreset_ratio=0.05)
    model = PatchCore(cfg, device="cpu")
    print(f"      特征维度 {model.extractor.out_dim}，device={model.device}")
    model.fit(imgs, fgs, batch_size=8)
    print(f"[3/4] 记忆库 {tuple(model.bank.shape)}")

    v_scores, _ = model.predict(vimgs, vfgs)
    thr = float(np.quantile(v_scores, 0.99))
    scores, maps = model.predict(timgs, tfgs)

    y_true = np.array([1 if m is not None and m.sum() > 0 else 0 for m in
                       [None if tmasks is None else tmasks[i] for i in range(len(timgs))]])
    auc = image_auroc(y_true, scores)
    m = image_level_metrics(y_true, scores, thr)
    mau = pixel_auroc(maps, tmasks) if tmasks is not None else float("nan")
    pro = pro_aupro(maps, tmasks, y_true) if tmasks is not None else {}
    print(f"[4/4] image AUROC={auc:.4f} miss={m['miss_rate']:.3f} overkill={m['overkill_rate']:.3f} "
          f"pixel AUROC={mau:.4f} AUPRO={pro.get('aupro', float('nan')):.4f}")
    print(f"      rule_of_three(600) = {rule_of_three(600):.4f}")

    assert auc > 0.9, f"图像级 AUROC 过低: {auc}"
    assert mau > 0.6, f"像素级 AUROC 过低: {mau}"
    assert m["miss_rate"] <= 0.2, "漏检率过高"
    print("\n冒烟测试通过 ✅")


if __name__ == "__main__":
    main()
