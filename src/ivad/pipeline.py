"""端到端推理管线：YOLO 找工件 -> 对齐裁剪 -> PatchCore 判异 -> 还原到原图坐标。"""
from __future__ import annotations

import json
import os
from typing import List, Optional

import cv2
import numpy as np

from .patchcore import PatchCore, PatchCoreConfig
from .utils import foreground_mask, letterbox


def crop_with_margin(box, w, h, margin=0.06):
    x0, y0, x1, y1 = box
    dx, dy = (x1 - x0) * margin, (y1 - y0) * margin
    return (int(max(0, x0 - dx)), int(max(0, y0 - dy)),
            int(min(w - 1, x1 + dx)), int(min(h - 1, y1 + dy)))


def poly_to_mask(polys, w, h):
    m = np.zeros((h, w), np.uint8)
    for p in polys:
        if len(p) >= 3:
            cv2.fillPoly(m, [np.asarray(p, dtype=np.int32)], 255)
    return m


def letterbox_mask(mask, meta):
    r = cv2.resize(mask, (meta["new_w"], meta["new_h"]), interpolation=cv2.INTER_NEAREST)
    out = np.zeros((meta["size"], meta["size"]), np.uint8)
    out[meta["top"]:meta["top"] + meta["new_h"], meta["left"]:meta["left"] + meta["new_w"]] = r
    return out


class IVADPipeline:
    """一个工件一张图的生产线判定器。

    判定规则：任何一个工件分数 >= thr 就判 NG，并给出该缺陷所在位置的热力图。
    """

    def __init__(self, bank_path: str, thr: float, yolo_path: Optional[str] = None,
                 size: int = 256, imgsz: int = 640, conf: float = 0.25,
                 margin: float = 0.06, device: str = "cuda"):
        self.pc = PatchCore(PatchCoreConfig(input_size=size), device=device)
        self.pc.load(bank_path)
        self.thr = float(thr)
        self.size, self.imgsz, self.conf, self.margin = size, imgsz, conf, margin
        self.yolo = None
        if yolo_path:
            from ultralytics import YOLO
            self.yolo = YOLO(yolo_path)

    @classmethod
    def from_category(cls, category: str, yolo_path: Optional[str] = None,
                      runs_dir: str = "runs", **kw) -> "IVADPipeline":
        bank = os.path.join(runs_dir, f"bank_{category}.npz")
        thrf = os.path.join(runs_dir, f"thr_{category}.json")
        with open(thrf, encoding="utf-8") as f:
            thr = json.load(f)["thr"]
        return cls(bank, thr, yolo_path, **kw)

    def predict(self, bgr: np.ndarray, whole_image_if_empty: bool = False) -> dict:
        h, w = bgr.shape[:2]
        crops, metas, fgms, objects = [], [], [], []

        if self.yolo is not None:
            res = self.yolo.predict(bgr, imgsz=self.imgsz, conf=self.conf, verbose=False)[0]
            xyxy = res.boxes.xyxy.cpu().numpy() if res.boxes is not None else np.zeros((0, 4))
            for k in range(len(xyxy)):
                box = crop_with_margin(xyxy[k], w, h, self.margin)
                x0, y0, x1, y1 = box
                if x1 - x0 < 16 or y1 - y0 < 16:
                    continue
                crop = bgr[y0:y1, x0:x1]
                if res.masks is not None and k < len(res.masks.xy):
                    fgm = poly_to_mask([res.masks.xy[k]], w, h)[y0:y1, x0:x1]
                else:
                    fgm = foreground_mask(crop) * 255
                lb, meta = letterbox(crop, self.size)
                crops.append(cv2.cvtColor(lb, cv2.COLOR_BGR2RGB))
                fgms.append(letterbox_mask(fgm, meta))
                metas.append((meta, box))
                objects.append({"box": [float(v) for v in box]})
        elif whole_image_if_empty:
            lb, meta = letterbox(bgr, self.size)
            crops.append(cv2.cvtColor(lb, cv2.COLOR_BGR2RGB))
            fgms.append(letterbox_mask(np.full((h, w), 255, np.uint8), meta))
            metas.append((meta, (0, 0, w - 1, h - 1)))
            objects.append({"box": [0.0, 0.0, float(w - 1), float(h - 1)]})

        full_map = np.zeros((h, w), np.float32)
        if crops:
            scores, amaps = self.pc.predict(np.stack(crops), np.stack(fgms))
            for obj, sc, am, (meta, (x0, y0, x1, y1)) in zip(objects, scores, amaps, metas):
                inner = am[meta["top"]:meta["top"] + meta["new_h"],
                           meta["left"]:meta["left"] + meta["new_w"]]
                inner = cv2.resize(inner, (x1 - x0, y1 - y0), interpolation=cv2.INTER_LINEAR)
                np.maximum(full_map[y0:y1, x0:x1], inner, out=full_map[y0:y1, x0:x1])
                obj["score"] = float(sc)
                obj["ng"] = bool(sc >= self.thr)
            score = float(max(o["score"] for o in objects))
        else:
            score = 0.0

        return {
            "score": score,
            "pred_ng": bool(score >= self.thr),
            "threshold": self.thr,
            "n_obj": len(objects),
            "objects": objects,
            "anomaly_map": full_map,
        }

    def render(self, bgr: np.ndarray, result: dict) -> np.ndarray:
        from .utils import heatmap_overlay
        out = heatmap_overlay(bgr, result["anomaly_map"] / max(self.thr * 2, 1e-6))
        for o in result["objects"]:
            x0, y0, x1, y1 = [int(v) for v in o["box"]]
            color = (0, 0, 255) if o.get("ng") else (0, 200, 0)
            cv2.rectangle(out, (x0, y0), (x1, y1), color, 2)
            cv2.putText(out, f"{o.get('score', 0):.3f}", (x0 + 4, max(16, y0 - 6)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)
        tag = "NG" if result["pred_ng"] else "OK"
        cv2.putText(out, f"{tag}  score={result['score']:.3f}  thr={result['threshold']:.3f}",
                    (10, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.8,
                    (0, 0, 255) if result["pred_ng"] else (0, 180, 0), 2)
        return out
