"""数据集读取小工具：ROI 数据集目录 -> numpy 数组。"""
from __future__ import annotations

import glob
import os
from typing import List, Optional, Tuple

import cv2
import numpy as np

from .utils import imread, imread_gray


def list_images(d: str) -> List[str]:
    """列出主图，排除配套的 _fg / _mask 文件。"""
    out = []
    for p in sorted(glob.glob(os.path.join(d, "*.png"))):
        stem = os.path.splitext(os.path.basename(p))[0]
        if stem.endswith("_fg") or stem.endswith("_mask"):
            continue
        out.append(p)
    return out


def load_roi(root: str, split: str, label: Optional[str] = None, size: int = 256):
    """返回 (imgs RGB[N,H,W,3], fgs [N,H,W], masks [N,H,W] 或 None, stems)。"""
    sub = os.path.join(root, split)
    dirs = [os.path.join(sub, label)] if label else \
        sorted(d for d in glob.glob(os.path.join(sub, "*")) if os.path.isdir(d))
    imgs, fgs, masks, stems = [], [], [], []
    has_mask = False
    for d in dirs:
        for p in list_images(d):
            stem = os.path.splitext(os.path.basename(p))[0]
            imgs.append(cv2.cvtColor(imread(p), cv2.COLOR_BGR2RGB))
            fgp = os.path.join(d, f"{stem}_fg.png")
            fgs.append(imread_gray(fgp) if os.path.exists(fgp)
                       else np.full(imgs[-1].shape[:2], 255, np.uint8))
            mkp = os.path.join(d, f"{stem}_mask.png")
            if os.path.exists(mkp):
                masks.append((imread_gray(mkp) > 0).astype(np.uint8) * 255)
                has_mask = True
            else:
                masks.append(np.zeros(imgs[-1].shape[:2], np.uint8))
            stems.append(os.path.join(os.path.basename(d), stem))
    if not imgs:
        raise FileNotFoundError(f"{sub} 下没有图片")
    arr = lambda xs: np.stack(xs) if xs else None
    return arr(imgs), arr(fgs), (arr(masks) if has_mask else None), stems
