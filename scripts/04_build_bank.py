"""Step 4：只用正常样本构建 PatchCore 记忆库，并用正常验证集标定阈值。

用法
    python scripts/04_build_bank.py --category metal_nut --coreset-ratio 0.01
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from ivad.data import load_roi  # noqa: E402
from ivad.metrics import calibrate_threshold  # noqa: E402
from ivad.patchcore import PatchCore, PatchCoreConfig  # noqa: E402
from ivad.utils import ensure_dir, save_json  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--roi", default="data/roi")
    ap.add_argument("--category", default="metal_nut")
    ap.add_argument("--out", default="runs")
    ap.add_argument("--size", type=int, default=256)
    ap.add_argument("--coreset-ratio", type=float, default=0.01)
    ap.add_argument("--max-patch-bank", type=int, default=30000)
    ap.add_argument("--num-neighbors", type=int, default=9)
    ap.add_argument("--score-mode", default="reweighted", choices=["reweighted", "min"])
    ap.add_argument("--no-fg-mask", action="store_true", help="消融：把背景 patch 也放进记忆库")
    ap.add_argument("--calib-images", default=None,
                    help="系统级标定用的良品场景图目录（如 data/det/images/val），与 --yolo 配合")
    ap.add_argument("--yolo", default=None, help="标定时用的 best.pt，保证与线上同一套裁剪规则")
    ap.add_argument("--alpha", type=float, default=0.01, help="目标过杀率，默认 1%%")
    ap.add_argument("--device", default="cuda")
    args = ap.parse_args()

    root = os.path.join(args.roi, args.category)
    imgs, fgs, _, _ = load_roi(root, "train", size=args.size)
    vimgs, vfgs, _, _ = load_roi(root, "val", size=args.size)
    print(f"训练正常样本 {len(imgs)} 张，验证正常样本 {len(vimgs)} 张")

    cfg = PatchCoreConfig(
        input_size=args.size,
        coreset_ratio=args.coreset_ratio,
        max_patch_bank=args.max_patch_bank,
        num_neighbors=args.num_neighbors,
        score_mode=args.score_mode,
        use_fg_mask=not args.no_fg_mask,
    )
    model = PatchCore(cfg, device=args.device)
    print(f"device = {model.device}")

    t0 = time.time()
    model.fit(imgs, None if args.no_fg_mask else fgs)
    print(f"建库耗时 {time.time() - t0:.1f}s，记忆库 {tuple(model.bank.shape)}")

    t0 = time.time()
    v_scores, _ = model.predict(vimgs, None if args.no_fg_mask else vfgs)
    per_img = (time.time() - t0) / max(1, len(vimgs))

    ensure_dir(args.out)
    bank_path = os.path.join(args.out, f"bank_{args.category}.npz")
    thr_path = os.path.join(args.out, f"thr_{args.category}.json")
    model.save(bank_path)

    info = {
        "category": args.category,
        "bank_size": int(model.bank.shape[0]),
        "feat_dim": int(model.bank.shape[1]),
        "n_train": int(len(imgs)),
        "n_val": int(len(vimgs)),
        "normal_score_mean": float(v_scores.mean()),
        "normal_score_std": float(v_scores.std()),
        "normal_score_max": float(v_scores.max()),
        # 主阈值：良品分数 99% 分位，等价于目标过杀率 ≈ 1%
        "thr": calibrate_threshold(v_scores, "quantile", alpha=args.alpha),
        # 备选：3σ 准则，样本少时更稳，样本多时更保守
        "thr_3sigma": calibrate_threshold(v_scores, "mean_std", k=3.0),
        "normal_scores": [round(float(x), 6) for x in v_scores],
        "cfg": {k: v for k, v in cfg.__dict__.items()},
        "infer_ms_per_image": per_img * 1000,
    }
    save_json(thr_path, info)

    # ---- 系统级标定：在“和线上完全一致的推理形态”上重新标阈值
    # 训练用的是 ROI 裁剪图，线上是 YOLO 框出来的 crop，两者尺度与背景占比不同，
    # 分数分布必然整体平移。阈值必须落在部署形态的数据上，否则过杀率会失控。
    if args.calib_images and args.yolo:
        import glob
        from ivad.pipeline import IVADPipeline
        from ivad.utils import imread

        pipe = IVADPipeline(bank_path, info["thr"], args.yolo,
                            size=args.size, device=args.device)
        files = sorted(p for p in glob.glob(os.path.join(args.calib_images, "*"))
                       if p.lower().endswith((".jpg", ".jpeg", ".png")))
        s = np.array([pipe.predict(imread(p))["score"] for p in files])
        sys_path = os.path.join(args.out, f"thr_{args.category}_system.json")
        save_json(sys_path, {
            "category": args.category,
            "thr": float(np.quantile(s, 1 - args.alpha)),
            "thr_3sigma": float(s.mean() + 3 * s.std()),
            "n_calib_images": len(files),
            "calib_dir": args.calib_images,
            "calib_score_mean": float(s.mean()),
            "calib_score_std": float(s.std()),
            "calib_score_max": float(s.max()),
            "roi_level_thr": info["thr"],
            "alpha": args.alpha,
            "note": "系统级阈值：YOLO 裁剪 + PatchCore 全链路在良品场景图上标定",
        })
        print(f"系统级阈值 {np.quantile(s, 1 - args.alpha):.4f}（{len(files)} 张良品场景图）"
              f" -> {sys_path}")

    print(json.dumps({k: v for k, v in info.items() if k != "normal_scores"},
                     ensure_ascii=False, indent=2))
    print(f"已保存: {bank_path}\n         {thr_path}")


if __name__ == "__main__":
    main()
