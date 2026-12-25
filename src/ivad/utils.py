"""通用工具：中文路径读写、letterbox、前景/ROI 估计、随机种子。"""
from __future__ import annotations

import json
import os
import random
from typing import Optional, Tuple

import cv2
import numpy as np


# --------------------------------------------------------------------------- IO
def imread(path: str) -> np.ndarray:
    """支持中文/空格路径的图片读取（cv2.imread 在 Windows 中文路径会失败）。"""
    data = np.fromfile(path, dtype=np.uint8)
    img = cv2.imdecode(data, cv2.IMREAD_COLOR)
    if img is None:
        raise FileNotFoundError(f"无法读取图片: {path}")
    return img


def imread_gray(path: str) -> np.ndarray:
    data = np.fromfile(path, dtype=np.uint8)
    img = cv2.imdecode(data, cv2.IMREAD_GRAYSCALE)
    if img is None:
        raise FileNotFoundError(f"无法读取图片: {path}")
    return img


def imwrite(path: str, img: np.ndarray) -> None:
    ensure_dir(os.path.dirname(path) or ".")
    ext = os.path.splitext(path)[1] or ".png"
    ok, buf = cv2.imencode(ext, img)
    if not ok:
        raise IOError(f"编码失败: {path}")
    buf.tofile(path)


def ensure_dir(path: str) -> None:
    if path:
        os.makedirs(path, exist_ok=True)


def save_json(path: str, obj) -> None:
    ensure_dir(os.path.dirname(path) or ".")
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=2)


def load_json(path: str):
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def set_seed(seed: int = 0) -> None:
    random.seed(seed)
    np.random.seed(seed)


# ------------------------------------------------------------------- letterbox
def letterbox(img: np.ndarray, size: int = 256, pad_value: int = 114):
    """等比缩放 + 居中填充到 size×size，返回 (图像, meta)。

    meta 记录缩放比与左上角偏移，用于把网络输出的低分辨率结果精确映射回原图。
    """
    h, w = img.shape[:2]
    scale = min(size / w, size / h)
    nw, nh = max(1, int(round(w * scale))), max(1, int(round(h * scale)))
    interp = cv2.INTER_AREA if scale < 1 else cv2.INTER_LINEAR
    resized = cv2.resize(img, (nw, nh), interpolation=interp)
    out = np.full((size, size, img.shape[2]) if img.ndim == 3 else (size, size),
                  pad_value, dtype=img.dtype)
    left, top = (size - nw) // 2, (size - nh) // 2
    out[top:top + nh, left:left + nw] = resized
    meta = {"scale": scale, "left": left, "top": top, "new_w": nw, "new_h": nh, "size": size}
    return out, meta


def unletterbox(arr: np.ndarray, meta: dict) -> np.ndarray:
    """把 letterbox 空间里的任意分辨率结果裁回有效区域（不做插值）。"""
    top, left = meta["top"], meta["left"]
    return arr[top:top + meta["new_h"], left:left + meta["new_w"]]


# --------------------------------------------------------------- ROI / 前景
def foreground_mask(img: np.ndarray, min_area_ratio: float = 0.03) -> np.ndarray:
    """Otsu + 连通域估计工件前景，返回 uint8 {0,1} 掩码（与 img 同尺寸）。

    先判断图像四边属于亮类还是暗类，工件取“非背景”那一类，
    这样明场/暗场两种打光都能用；失败时回退到中心椭圆。
    """
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) if img.ndim == 3 else img
    gray = cv2.GaussianBlur(gray, (5, 5), 0)
    th_val, _ = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)

    border = np.concatenate([gray[0, :], gray[-1, :], gray[:, 0], gray[:, -1]])
    border_is_bright = float((border > th_val).mean()) > 0.5
    fg = (gray <= th_val) if border_is_bright else (gray > th_val)
    fg = fg.astype(np.uint8) * 255

    k = max(3, int(round(min(img.shape[:2]) * 0.02)) | 1)
    fg = cv2.morphologyEx(fg, cv2.MORPH_OPEN, np.ones((k, k), np.uint8))
    fg = cv2.morphologyEx(fg, cv2.MORPH_CLOSE, np.ones((k * 2 + 1, k * 2 + 1), np.uint8))

    n, lab, stats, _ = cv2.connectedComponentsWithStats(fg, 8)
    if n <= 1:
        return _center_ellipse(img.shape[:2])
    idx = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
    fg = ((lab == idx).astype(np.uint8)) * 255

    ratio = fg.mean() / 255.0
    if ratio < min_area_ratio or ratio > 0.98:
        return _center_ellipse(img.shape[:2])

    # 填洞
    cnts, _ = cv2.findContours(fg, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    filled = np.zeros_like(fg)
    cv2.drawContours(filled, cnts, -1, 255, thickness=-1)
    return (filled > 0).astype(np.uint8)


def _center_ellipse(shape) -> np.ndarray:
    h, w = shape
    m = np.zeros((h, w), np.uint8)
    cv2.ellipse(m, (w // 2, h // 2), (int(w * 0.38), int(h * 0.38)), 0, 0, 360, 1, -1)
    return m


def mask_to_bbox(mask: np.ndarray, margin: float = 0.06) -> Tuple[int, int, int, int]:
    """由二值掩码求外接框（含向外扩张的 margin，比例基于框自身尺寸）。"""
    ys, xs = np.where(mask > 0)
    if len(xs) == 0:
        h, w = mask.shape
        return 0, 0, w, h
    x0, x1 = int(xs.min()), int(xs.max())
    y0, y1 = int(ys.min()), int(ys.max())
    bw, bh = x1 - x0 + 1, y1 - y0 + 1
    dx, dy = int(round(bw * margin)), int(round(bh * margin))
    h, w = mask.shape
    return max(0, x0 - dx), max(0, y0 - dy), min(w - 1, x1 + dx), min(h - 1, y1 + dy)


# ------------------------------------------------------------------ 可视化
def heatmap_overlay(img: np.ndarray, amap: np.ndarray, alpha: float = 0.45) -> np.ndarray:
    """把 [0,1] 的异常热力图叠加到 BGR 图上。"""
    amap = np.clip(amap, 0, 1)
    hm = cv2.applyColorMap((amap * 255).astype(np.uint8), cv2.COLORMAP_JET)
    if hm.shape[:2] != img.shape[:2]:
        hm = cv2.resize(hm, (img.shape[1], img.shape[0]), interpolation=cv2.INTER_LINEAR)
    out = img.copy()
    m = (amap > 0.05).astype(np.float32)[..., None]
    out = (out * (1 - alpha * m) + hm * (alpha * m)).astype(np.uint8)
    return out
