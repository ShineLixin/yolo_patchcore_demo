"""PatchCore：只用正常样本训练的无监督异常检测（特征记忆库 + 最近邻打分）。"""
from __future__ import annotations

import json
import os
from dataclasses import dataclass, asdict, field
from typing import Optional, Sequence

import cv2
import numpy as np
import torch
import torch.nn.functional as F

from .coreset import greedy_coreset
from .features import PatchFeatureExtractor


@dataclass
class PatchCoreConfig:
    backbone: str = "wide_resnet50_2"
    layers: Sequence[str] = field(default_factory=lambda: ("layer2", "layer3"))
    input_size: int = 256          # 网络输入边长
    coreset_ratio: float = 0.01    # 记忆库保留比例；MVTec 单类约 1%~10%
    max_patch_bank: int = 30000    # 记忆库硬上限，防止显存/内存爆掉
    num_neighbors: int = 9         # kNN 的 k
    score_mode: str = "reweighted"  # reweighted | min
    use_fg_mask: bool = True       # 只用前景 patch 建库（复杂背景关键）
    map_blur_sigma: float = 4.0    # 异常图高斯平滑，显著提升像素级指标
    photometric_norm: bool = False  # 逐图亮度归一化：本 demo 上反而抹掉判别信号，默认关


class PatchCore:
    def __init__(self, cfg: PatchCoreConfig, device: str = "cuda"):
        self.cfg = cfg
        self.device = torch.device(device if torch.cuda.is_available() else "cpu")
        self.extractor = PatchFeatureExtractor(cfg.backbone, cfg.layers).to(self.device)
        self.bank: Optional[torch.Tensor] = None   # (M, D) float32 on CPU
        self.index = None                          # faiss.IndexFlatL2
        self.grid_hw: Optional[tuple] = None

    # ------------------------------------------------------------------ 建库
    def _to_tensor(self, imgs: np.ndarray) -> torch.Tensor:
        t = torch.from_numpy(imgs).float().div_(255.0).permute(0, 3, 1, 2).to(self.device)
        if self.cfg.photometric_norm:
            m = t.mean(dim=(1, 2, 3), keepdim=True)
            s = t.std(dim=(1, 2, 3), keepdim=True).clamp_min(1e-3)
            t = (t - m) / s
        return t

    @torch.no_grad()
    def embed_batch(self, imgs_hwc: np.ndarray, masks: Optional[np.ndarray] = None):
        """imgs_hwc: (B,H,W,3) uint8 -> (B, P, D) patch 特征, (B, P) 前景标记"""
        x = PatchFeatureExtractor.preprocess(self._to_tensor(imgs_hwc))
        feats = self.extractor.embed(x)                 # (B, P, D)
        b, p, d = feats.shape
        self.grid_hw = (int(round(self.cfg.input_size / self.extractor.stride)),
                        int(round(self.cfg.input_size / self.extractor.stride)))
        if masks is None:
            keep = torch.ones(b, p, dtype=torch.bool, device=self.device)
        else:
            m = torch.from_numpy(masks).float().unsqueeze(1).to(self.device)  # (B,1,H,W)
            m = F.interpolate(m, size=self.grid_hw, mode="nearest")[:, 0] > 0.5
            keep = m.reshape(b, p)
        return feats, keep

    @torch.no_grad()
    def fit(self, imgs_hwc: np.ndarray, masks: Optional[np.ndarray] = None,
            batch_size: int = 8, verbose: bool = True) -> None:
        pool = []
        n = len(imgs_hwc)
        for i in range(0, n, batch_size):
            feats, keep = self.embed_batch(imgs_hwc[i:i + batch_size],
                                           None if masks is None else masks[i:i + batch_size])
            if self.cfg.use_fg_mask and masks is not None:
                for j in range(feats.shape[0]):
                    pool.append(feats[j][keep[j]])
            else:
                pool.append(feats.reshape(-1, feats.shape[-1]))
            if verbose:
                print(f"\r  特征提取 {min(i + batch_size, n)}/{n}", end="", flush=True)
        if verbose:
            print()

        feats = torch.cat(pool, dim=0)
        total = feats.shape[0]
        if total > self.cfg.max_patch_bank:
            g = torch.Generator(device=feats.device).manual_seed(0)
            idx = torch.randperm(total, generator=g, device=feats.device)[: self.cfg.max_patch_bank]
            feats = feats[idx]
            total = feats.shape[0]

        n_select = max(64, int(total * self.cfg.coreset_ratio))
        if verbose:
            print(f"  patch 总数 {total} -> coreset 保留 {n_select}（ratio={self.cfg.coreset_ratio}）")
        sel = greedy_coreset(feats, n_select, proj_dim=128)
        self.bank = feats[sel].contiguous().cpu()

        import faiss  # 延迟导入，训练历史可复现时更安全
        self.index = faiss.IndexFlatL2(self.bank.shape[1])
        self.index.add(self.bank.numpy())

    # ------------------------------------------------------------------ 打分
    @torch.no_grad()
    def predict(self, imgs_hwc: np.ndarray, masks: Optional[np.ndarray] = None,
                batch_size: int = 8):
        """返回 (image_scores (B,), anomaly_maps (B,S,S) float32 in [0,1])。"""
        assert self.index is not None, "请先 fit() 或 load()"
        scores, maps = [], []
        for i in range(0, len(imgs_hwc), batch_size):
            feats, keep = self.embed_batch(imgs_hwc[i:i + batch_size],
                                           None if masks is None else masks[i:i + batch_size])
            b, p, d = feats.shape
            q = feats.reshape(-1, d).float().cpu().numpy()
            dist, _ = self.index.search(q, self.cfg.num_neighbors)
            if self.cfg.score_mode == "reweighted":
                w = torch.softmax(torch.from_numpy(-dist), dim=1).numpy()
                s = (w * dist).sum(1) / np.maximum(w.sum(1), 1e-8)
            else:
                s = dist[:, 0]
            s = torch.from_numpy(s).float().reshape(b, p)

            if self.cfg.use_fg_mask and masks is not None:
                s = s * keep.float().cpu()    # 背景 patch 不计分（s 为 CPU 张量，keep 需同设备）

            h, w_ = self.grid_hw
            amap = s.reshape(b, 1, h, w_)
            amap = F.interpolate(amap, size=(self.cfg.input_size, self.cfg.input_size),
                                 mode="bilinear", align_corners=False)
            if self.cfg.map_blur_sigma > 0:
                amap = _gaussian_blur(amap, self.cfg.map_blur_sigma)
            score = amap.reshape(b, -1).max(dim=1).values
            scores.append(score)
            maps.append(amap[:, 0])
        return torch.cat(scores).numpy(), torch.cat(maps).numpy()

    # ------------------------------------------------------------------ 存取
    def save(self, path: str) -> None:
        assert self.bank is not None
        np.savez_compressed(path, bank=self.bank.numpy(),
                            meta=json.dumps(asdict(self.cfg) | {"grid_hw": self.grid_hw}))

    def load(self, path: str) -> "PatchCore":
        z = np.load(path, allow_pickle=True)
        meta = json.loads(str(z["meta"]))
        self.grid_hw = tuple(meta.pop("grid_hw", [0, 0]))
        for k, v in meta.items():
            if hasattr(self.cfg, k):
                setattr(self.cfg, k, v)
        self.bank = torch.from_numpy(z["bank"])
        import faiss
        self.index = faiss.IndexFlatL2(self.bank.shape[1])
        self.index.add(self.bank.numpy())
        return self


def _gaussian_blur(x: torch.Tensor, sigma: float) -> torch.Tensor:
    radius = max(1, int(3 * sigma))
    k = torch.arange(-radius, radius + 1, dtype=torch.float32, device=x.device)
    k = torch.exp(-(k ** 2) / (2 * sigma ** 2))
    k = k / k.sum()
    x = F.conv2d(x, k.view(1, 1, -1, 1), padding=(radius, 0))
    x = F.conv2d(x, k.view(1, 1, 1, -1), padding=(0, radius))
    return x


def load_image_rgb(path: str, size: int = 256, pad_value: int = 114):
    """读图 + letterbox，返回 (RGB uint8, meta)。PatchCore 与 YOLO 都走这套预处理。"""
    from .utils import imread, letterbox
    bgr = imread(path)
    box, meta = letterbox(bgr, size, pad_value)
    return cv2.cvtColor(box, cv2.COLOR_BGR2RGB), meta
