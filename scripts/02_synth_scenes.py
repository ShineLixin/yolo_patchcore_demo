"""Step 2：把 ROI 样本合成为“带复杂背景的产线场景图”，自动产出 YOLO 标注。

为什么需要这一步：MVTec 的原图是单工件、干净背景、基本居中，
直接拿它训 YOLO 没有意义。合成场景能同时得到三样东西——
复杂背景、多目标、精确到像素的标注——而且不需要人工标注。

输出 data/det/
    images/{train,val,test}/*.jpg
    labels_det/{split}/*.txt    bbox 标注（cx cy w h）
    labels_seg/{split}/*.txt    多边形标注（实例分割用）
    masks/{split}/*.png         缺陷像素真值（仅 test）
    scenes.csv                  清单：图像 / 目标数 / 是否含缺陷

用法
    python scripts/02_synth_scenes.py --category metal_nut --train 300 --val 60 --test 200
    python scripts/02_synth_scenes.py --category metal_nut --bg-dir data/backgrounds   # 用真实产线背景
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
from ivad.utils import ensure_dir, imread, imread_gray, imwrite, mask_to_bbox, set_seed  # noqa: E402


# ----------------------------------------------------------------- 素材加载
def collect(root: str, split: str):
    """返回 [{img, fg, mask, label}]，_fg/_mask 后缀的文件要与主图配对。"""
    items = []
    for lab in sorted(os.listdir(os.path.join(root, split))):
        d = os.path.join(root, split, lab)
        if not os.path.isdir(d):
            continue
        for p in sorted(glob.glob(os.path.join(d, "*.png"))):
            stem = os.path.splitext(os.path.basename(p))[0]
            if stem.endswith("_fg") or stem.endswith("_mask"):
                continue
            fg_p = os.path.join(d, f"{stem}_fg.png")
            mk_p = os.path.join(d, f"{stem}_mask.png")
            items.append({
                "img": p,
                "fg": fg_p if os.path.exists(fg_p) else None,
                "mask": mk_p if os.path.exists(mk_p) else None,
                "label": lab,
            })
    return items


def synth_bg(h: int, w: int, rng: np.random.Generator) -> np.ndarray:
    """程序化生成“车间背景”：金属台面渐变 + 低频污渍 + 传送带/螺丝等干扰物。"""
    base1 = float(rng.integers(45, 90))
    base2 = base1 * float(rng.uniform(0.55, 1.0))
    tint = rng.normal(0, 4, 3)  # 轻微偏色，模拟不同色温的车间灯
    c1 = np.clip(base1 + tint, 0, 255).astype(np.float32)
    c2 = np.clip(base2 + tint, 0, 255).astype(np.float32)
    g = np.linspace(0, 1, h).reshape(h, 1, 1).astype(np.float32)
    img = np.broadcast_to(c1.reshape(1, 1, 3) * (1 - g) + c2.reshape(1, 1, 3) * g,
                          (h, w, 3)).copy()

    low = rng.normal(0, 12, (max(2, h // 40), max(2, w // 40))).astype(np.float32)
    low = cv2.resize(low, (w, h), interpolation=cv2.INTER_CUBIC)[..., None]
    img = img + low

    for _ in range(rng.integers(2, 6)):  # 划痕 / 胶带 / 线缆
        p1 = (int(rng.integers(0, w)), int(rng.integers(0, h)))
        p2 = (int(rng.integers(0, w)), int(rng.integers(0, h)))
        v = int(rng.integers(18, 110))
        cv2.line(img, p1, p2, (v, v, v), int(rng.integers(1, 4)))
    for _ in range(rng.integers(2, 5)):  # 螺丝孔 / 铆钉
        c = (int(rng.integers(0, w)), int(rng.integers(0, h)))
        r = int(rng.integers(6, 18))
        v = int(rng.integers(15, 70))
        cv2.circle(img, c, r, (v, v, v), -1)
    img = np.clip(img, 0, 255).astype(np.uint8)
    return cv2.GaussianBlur(img, (3, 3), 0)


def rotate_pad(img, fg, gt, angle):
    h, w = img.shape[:2]
    diag = int(np.ceil(np.hypot(h, w))) + 2
    canvas = np.zeros((diag, diag, 3), np.uint8)
    cm = np.zeros((diag, diag), np.uint8)
    cg = np.zeros((diag, diag), np.uint8)
    oy, ox = (diag - h) // 2, (diag - w) // 2
    canvas[oy:oy + h, ox:ox + w] = img
    cm[oy:oy + h, ox:ox + w] = fg
    cg[oy:oy + h, ox:ox + w] = gt
    M = cv2.getRotationMatrix2D((diag / 2, diag / 2), angle, 1.0)
    rc = cv2.warpAffine(canvas, M, (diag, diag), flags=cv2.INTER_LINEAR, borderValue=(0, 0, 0))
    rm = cv2.warpAffine(cm, M, (diag, diag), flags=cv2.INTER_NEAREST)
    rg = cv2.warpAffine(cg, M, (diag, diag), flags=cv2.INTER_NEAREST)
    x0, y0, x1, y1 = mask_to_bbox(rm > 0, margin=0.0)
    return rc[y0:y1 + 1, x0:x1 + 1], rm[y0:y1 + 1, x0:x1 + 1], rg[y0:y1 + 1, x0:x1 + 1]


def _iou(a, b) -> float:
    ix = max(0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    ua = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / max(1, ua)


def paste(scene, inst, defect, obj, fg, gt, x, y, rng):
    th, tw = obj.shape[:2]
    h, w = scene.shape[:2]
    x, y = int(np.clip(x, 0, w - tw)), int(np.clip(y, 0, h - th))

    # 光照扰动：模拟不同工位灯
    gain = float(rng.uniform(0.96, 1.04))
    bias = float(rng.uniform(-4, 4))
    obj = np.clip(obj.astype(np.float32) * gain + bias, 0, 255).astype(np.uint8)

    alpha = cv2.GaussianBlur(fg.astype(np.float32) / 255.0, (5, 5), 1.0)[..., None]
    roi = scene[y:y + th, x:x + tw].astype(np.float32)
    scene[y:y + th, x:x + tw] = np.clip(roi * (1 - alpha) + obj * alpha, 0, 255).astype(np.uint8)

    m = fg > 127
    inst[y:y + th, x:x + tw] |= m
    if gt is not None:
        defect[y:y + th, x:x + tw] |= (gt > 127)


def write_labels(stem, inst, out_det, out_seg, split, cls=0):
    """同时写 bbox 与多边形两种标注格式。"""
    cnts, _ = cv2.findContours((inst > 0).astype(np.uint8), cv2.RETR_EXTERNAL,
                               cv2.CHAIN_APPROX_SIMPLE)
    cnts = [c for c in cnts if cv2.contourArea(c) > 30]
    h, w = inst.shape[:2]

    ensure_dir(os.path.join(out_det, split))
    ensure_dir(os.path.join(out_seg, split))
    with open(os.path.join(out_det, split, f"{stem}.txt"), "w") as fd, \
            open(os.path.join(out_seg, split, f"{stem}.txt"), "w") as fs:
        for c in cnts:
            x, y, bw, bh = cv2.boundingRect(c)
            fd.write(f"{cls} {(x + bw / 2) / w:.6f} {(y + bh / 2) / h:.6f} {bw / w:.6f} {bh / h:.6f}\n")
            poly = cv2.approxPolyDP(c, 0.01 * cv2.arcLength(c, True), True).reshape(-1, 2)
            if len(poly) < 3:
                continue
            coords = " ".join(f"{px / w:.6f} {py / h:.6f}" for px, py in poly)
            fs.write(f"{cls} {coords}\n")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--roi", default=None, help="data/roi/<category>")
    ap.add_argument("--category", default="metal_nut")
    ap.add_argument("--out", default="data/det")
    ap.add_argument("--bg-dir", default=None, help="真实产线背景目录；不给则程序化生成")
    ap.add_argument("--train", type=int, default=300)
    ap.add_argument("--val", type=int, default=60)
    ap.add_argument("--test", type=int, default=200)
    ap.add_argument("--defect-ratio", type=float, default=0.5)
    ap.add_argument("--width", type=int, default=1024)
    ap.add_argument("--height", type=int, default=768)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    set_seed(args.seed)
    rng = np.random.default_rng(args.seed)

    roi_root = args.roi or os.path.join("data/roi", args.category)
    normals = collect(roi_root, "train") + collect(roi_root, "val")
    defects = [it for it in collect(roi_root, "test") if it["mask"] is not None]
    if not normals:
        raise SystemExit(f"{roi_root} 没有正常样本，先跑 01_prepare_roi.py")
    if not defects:
        raise SystemExit("没有带 _mask 的缺陷样本，检查 ground_truth 是否解压")

    bg_cache = []
    if args.bg_dir:
        for p in sorted(glob.glob(os.path.join(args.bg_dir, "*"))):
            if p.lower().endswith((".jpg", ".jpeg", ".png", ".bmp")):
                bg_cache.append(cv2.resize(imread(p), (args.width, args.height)))

    cache = {}
    for it in normals + defects:
        cache[it["img"]] = (imread(it["img"]),
                            imread_gray(it["fg"]) if it["fg"] else None,
                            imread_gray(it["mask"]) if it["mask"] else None)

    rows = [["split", "file", "n_obj", "has_defect", "defect_type"]]

    def make_scene(split: str, idx: int, use_defect: bool):
        h, w = args.height, args.width
        scene = (bg_cache[rng.integers(0, len(bg_cache))].copy() if bg_cache
                 else synth_bg(h, w, rng))
        inst = np.zeros((h, w), np.uint8)
        defect = np.zeros((h, w), np.uint8)

        n_obj = int(rng.integers(1, 3))
        placed = []
        pool = normals if not use_defect else defects
        d_it = pool[int(rng.integers(0, len(pool)))] if use_defect else None
        for k in range(n_obj):
            it = d_it if (use_defect and k == 0) else normals[int(rng.integers(0, len(normals)))]
            bgr, fg, gt = cache[it["img"]]
            if fg is None:
                fg = np.full(bgr.shape[:2], 255, np.uint8)
            if not use_defect or k != 0:
                gt = np.zeros(bgr.shape[:2], np.uint8)
            # ±12° 模拟治具定位公差与来料姿态差异；若现场姿态变化更大，
            # 必须在建库前做仿射对齐（见 README 的“对齐”一节），否则会被当成异常
            angle = float(rng.uniform(-12, 12))
            obj, ofg, ogt = rotate_pad(bgr, fg, gt, angle)
            scale = float(rng.uniform(0.45, 0.85)) * h / max(obj.shape[:2])
            tw, th = max(24, int(obj.shape[1] * scale)), max(24, int(obj.shape[0] * scale))
            if tw >= w or th >= h:
                continue
            obj = cv2.resize(obj, (tw, th), interpolation=cv2.INTER_AREA)
            ofg = cv2.resize(ofg, (tw, th), interpolation=cv2.INTER_NEAREST)
            ogt = cv2.resize(ogt, (tw, th), interpolation=cv2.INTER_NEAREST)
            # 避免工件大面积重叠：重叠会让被遮挡件看起来“异常”，是纯人为噪声
            x = y = 0
            for _ in range(24):
                cx_, cy_ = int(rng.integers(0, max(1, w - tw))), int(rng.integers(0, max(1, h - th)))
                box = (cx_, cy_, cx_ + tw, cy_ + th)
                if all(_iou(box, b) < 0.12 for b in placed):
                    x, y = cx_, cy_
                    placed.append(box)
                    break
            else:
                continue
            paste(scene, inst, defect, obj, ofg, ogt, x, y, rng)

        stem = f"{split}_{idx:05d}"
        imwrite(os.path.join(args.out, "images", split, f"{stem}.jpg"), scene)
        write_labels(stem, inst, os.path.join(args.out, "labels_det"),
                     os.path.join(args.out, "labels_seg"), split)
        if split == "test":
            imwrite(os.path.join(args.out, "masks", split, f"{stem}.png"),
                    (defect * 255).astype(np.uint8))
        rows.append([split, f"{stem}.jpg", n_obj,
                     int(defect.sum() > 0), d_it["label"] if (use_defect and d_it) else "good"])

    for split, n in (("train", args.train), ("val", args.val)):
        for i in range(n):
            make_scene(split, i, use_defect=False)
        print(f"{split}: {n} 张（全良品，供 YOLO 学检测工件）")

    n_def = int(round(args.test * args.defect_ratio))
    for i in range(args.test):
        make_scene("test", i, use_defect=(i < n_def))
        if (i + 1) % 50 == 0:
            print(f"test {i + 1}/{args.test}")
    print(f"test: {args.test} 张（含缺陷 {n_def} 张）")

    ensure_dir(args.out)
    with open(os.path.join(args.out, "scenes.csv"), "w", newline="", encoding="utf-8") as f:
        csv.writer(f).writerows(rows)
    print(f"完成：{args.out}。切换任务前先跑 03_train_yolo.py 会自动把对应标注拷到 labels/")


if __name__ == "__main__":
    main()
