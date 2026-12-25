"""Step 3：训练 YOLO 工件检测/分割模型（负责“在哪里”，不负责“有没有缺陷”）。

用法
    python scripts/03_train_yolo.py --task segment --model yolo26s-seg.pt --epochs 100
    python scripts/03_train_yolo.py --task detect  --model yolo26s.pt --epochs 60

说明
    Ultralytics 默认按 `images/` -> `labels/` 的规则找标注，所以训练前
    把 labels_det 或 labels_seg 拷到 labels/。同一份图像两套标注，切换任务只改这一步。
"""
from __future__ import annotations

import argparse
import os
import shutil
import sys

import yaml


def stage_labels(det_root: str, task: str) -> None:
    src = os.path.join(det_root, "labels_seg" if task == "segment" else "labels_det")
    dst = os.path.join(det_root, "labels")
    if os.path.abspath(src) == os.path.abspath(dst):
        return
    if os.path.isdir(dst):
        shutil.rmtree(dst)
    shutil.copytree(src, dst)
    print(f"标注已就位: {src} -> {dst}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--det-root", default="data/det")
    ap.add_argument("--task", default="segment", choices=["segment", "detect"])
    ap.add_argument("--model", default="yolo26s-seg.pt",
                    help="yolo26s-seg.pt / yolo11s-seg.pt / yolov8s-seg.pt，首次运行自动下载")
    ap.add_argument("--epochs", type=int, default=100)
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--device", default="0")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--project", default="runs/det")
    ap.add_argument("--name", default=None)
    ap.add_argument("--resume", action="store_true")
    args = ap.parse_args()

    det_root = os.path.abspath(args.det_root)
    if not os.path.isdir(os.path.join(det_root, "images", "train")):
        raise SystemExit("先跑 02_synth_scenes.py 生成场景数据")
    stage_labels(det_root, args.task)

    data_yaml = os.path.join(det_root, "data.yaml")
    with open(data_yaml, "w", encoding="utf-8") as f:
        yaml.safe_dump({
            "path": det_root,
            "train": "images/train",
            "val": "images/val",
            "test": "images/test",
            "names": {0: "part"},
        }, f, allow_unicode=True)

    from ultralytics import YOLO

    model = YOLO(args.model)
    model.train(
        data=data_yaml,
        epochs=args.epochs,
        imgsz=args.imgsz,
        batch=args.batch,
        device=args.device,
        workers=args.workers,
        project=os.path.abspath(args.project),
        name=args.name or f"{args.task}_{os.path.splitext(args.model)[0]}",
        exist_ok=True,
        resume=args.resume,
        # 工业场景的增强策略：几何小幅抖动（工件位姿变化有限），
        # 光照/色彩大幅抖动（换工位、换灯、反光是最常见的分布漂移来源）
        degrees=10.0, translate=0.05, scale=0.3, shear=2.0, perspective=0.0005,
        hsv_h=0.015, hsv_s=0.5, hsv_v=0.5,
        fliplr=0.5, flipud=0.2, mosaic=0.3, close_mosaic=10,
        patience=30, save_period=-1, plots=True,
    )

    metrics = model.val()
    print(f"box mAP50-95 = {metrics.box.map:.4f}, mAP50 = {metrics.box.map50:.4f}")
    if args.task == "segment":
        print(f"mask mAP50-95 = {metrics.seg.map:.4f}")
    print(f"权重: {model.trainer.save_dir}/weights/best.pt")


if __name__ == "__main__":
    main()
