"""评估指标：漏检率 / 过杀率 / AUROC / PRO，全部按工业验收口径实现。"""
from __future__ import annotations

from typing import Dict, List, Sequence

import numpy as np
from sklearn.metrics import roc_auc_score, roc_curve
from skimage.measure import label as cc_label


# ------------------------------------------------------------------ 图像级
def image_level_metrics(y_true: np.ndarray, scores: np.ndarray, thr: float) -> Dict[str, float]:
    """一张图 = 一个工件。positive 表示“有缺陷”，predicted positive 表示判 NG。"""
    y_true = np.asarray(y_true).astype(int)
    y_pred = (np.asarray(scores) >= thr).astype(int)
    tp = int(((y_pred == 1) & (y_true == 1)).sum())
    fp = int(((y_pred == 1) & (y_true == 0)).sum())
    tn = int(((y_pred == 0) & (y_true == 0)).sum())
    fn = int(((y_pred == 0) & (y_true == 1)).sum())

    pos, neg = tp + fn, fp + tn
    miss_rate = fn / pos if pos else float("nan")     # 漏检率 = 缺陷判成良品
    overkill = fp / neg if neg else float("nan")      # 过杀率 = 良品判成缺陷
    precision = tp / (tp + fp) if (tp + fp) else float("nan")
    recall = tp / pos if pos else float("nan")
    f1 = 2 * precision * recall / (precision + recall) if precision and recall and (precision + recall) > 0 else float("nan")
    return {
        "n_pos": pos, "n_neg": neg, "tp": tp, "fp": fp, "tn": tn, "fn": fn,
        "miss_rate": miss_rate, "overkill_rate": overkill,
        "precision": precision, "recall": recall, "f1": f1,
        "accuracy": (tp + tn) / max(1, pos + neg),
    }


def image_auroc(y_true: np.ndarray, scores: np.ndarray) -> float:
    y_true = np.asarray(y_true).astype(int)
    if y_true.min() == y_true.max():
        return float("nan")
    return float(roc_auc_score(y_true, scores))


def det_curve(y_true: np.ndarray, scores: np.ndarray, n_points: int = 300):
    """返回 (thresholds, 过杀率 FPR, 漏检率 FNR)，用于画 DET / ROC。"""
    fpr, tpr, thr = roc_curve(np.asarray(y_true).astype(int), scores)
    idx = np.linspace(0, len(thr) - 1, min(n_points, len(thr))).astype(int)
    return thr[idx], fpr[idx], 1.0 - tpr[idx]


def threshold_at_fpr(y_true: np.ndarray, scores: np.ndarray, target_fpr: float = 0.01) -> float:
    """给定目标过杀率，反解阈值（只用良品分数分位数，不依赖缺陷样本）。"""
    scores = np.asarray(scores)
    y_true = np.asarray(y_true).astype(int)
    normal = scores[y_true == 0]
    if normal.size == 0:
        return float(np.quantile(scores, 1 - target_fpr))
    return float(np.quantile(normal, 1 - target_fpr))


def calibrate_threshold(normal_scores: np.ndarray, mode: str = "quantile", alpha: float = 0.01,
                        k: float = 3.0) -> float:
    """只用正常样本标定阈值：quantile(1-alpha) 或 mean + k*std。"""
    s = np.asarray(normal_scores, dtype=np.float64).ravel()
    if mode == "quantile":
        return float(np.quantile(s, 1 - alpha))
    if mode == "mean_std":
        return float(s.mean() + k * s.std())
    raise ValueError(mode)


def rule_of_three(n: int, misses: int = 0, conf: float = 0.95) -> float:
    """0 漏检时的漏检率 95% 置信上界 ≈ 3/n，用于判断样本量够不够。"""
    if misses > 0:
        return float("nan")
    return 3.0 / max(1, n)


# ------------------------------------------------------------------ 像素级
def pixel_auroc(maps: Sequence[np.ndarray], gt_masks: Sequence[np.ndarray],
                max_neg: int = 1_500_000, seed: int = 0) -> float:
    """像素级 AUROC。

    缺陷像素全部保留，正常像素按每图预算随机下采样——图像级分辨率下负样本
    动辄上亿，全量计算既慢又吃内存，下采样后的 AUROC 估计几乎无偏。
    """
    rng = np.random.default_rng(seed)
    budget = max(2000, max_neg // max(1, len(maps)))
    pos_list, neg_list = [], []
    for m, g in zip(maps, gt_masks):
        gb = g > 0
        pos_list.append(m[gb])
        neg = m[~gb]
        if neg.size > budget:
            neg = neg[rng.choice(neg.size, budget, replace=False)]
        neg_list.append(neg)
    pos = np.concatenate(pos_list) if pos_list else np.array([])
    neg = np.concatenate(neg_list) if neg_list else np.array([])
    if pos.size == 0 or neg.size == 0:
        return float("nan")
    y = np.concatenate([np.ones(pos.size, np.uint8), np.zeros(neg.size, np.uint8)])
    return float(roc_auc_score(y, np.concatenate([pos, neg])))


def _regions(gt_mask: np.ndarray, min_area: int = 16) -> List[np.ndarray]:
    lab = cc_label(gt_mask > 0, connectivity=2)
    out = []
    for i in range(1, lab.max() + 1):
        r = lab == i
        if r.sum() >= min_area:
            out.append(r)
    return out


def pro_aupro(maps: Sequence[np.ndarray], gt_masks: Sequence[np.ndarray],
              is_anomaly: Sequence[int], fpr_limit: float = 0.3,
              n_thr: int = 80, max_neg_per_img: int = 20000,
              seed: int = 0) -> Dict[str, float]:
    """PRO（per-region overlap）与 AUPRO。

    PRO = 每个缺陷连通域被预测区域覆盖的比例，再对所有连通域取平均；
    与像素级 AUROC 相比，它不会被“大缺陷”主导，更贴近产线关心的“小瑕疵能否覆盖”。
    AUPRO = PRO-FPR 曲线在 FPR∈[0, fpr_limit] 上的归一化面积，论文取 0.3。
    FPR 用正常图上的随机像素子集估计，避免每次阈值都比较整幅图。
    """
    anom_idx = [i for i, a in enumerate(is_anomaly) if a == 1]
    norm_idx = [i for i, a in enumerate(is_anomaly) if a == 0]
    regs, reg_imgs = [], []
    for i in anom_idx:
        for r in _regions(gt_masks[i]):
            regs.append(r)
            reg_imgs.append(i)
    if not regs or not norm_idx:
        return {"pro": float("nan"), "aupro": float("nan")}

    rng = np.random.default_rng(seed)
    samples = []
    for i in norm_idx:
        v = maps[i].ravel()
        if v.size > max_neg_per_img:
            v = v[rng.choice(v.size, max_neg_per_img, replace=False)]
        samples.append(v)
    norm_px = np.concatenate(samples)

    all_scores = np.concatenate([maps[i].ravel() for i in anom_idx] +
                                [norm_px[:200000]])
    thr_list = np.quantile(all_scores, np.linspace(0.50, 0.9999, n_thr))

    pred_by_img = {i: maps[i] for i in anom_idx}
    pro_vals, fpr_vals = [], []
    for t in thr_list:
        pro = float(np.mean([(r & (pred_by_img[im] > t)).sum() / r.sum()
                             for r, im in zip(regs, reg_imgs)]))
        fpr = float((norm_px > t).mean())
        pro_vals.append(pro)
        fpr_vals.append(fpr)

    pro_vals = np.asarray(pro_vals)
    fpr_vals = np.asarray(fpr_vals)
    order = np.argsort(fpr_vals)
    fps, pros = fpr_vals[order], pro_vals[order]
    keep = fps <= fpr_limit
    if keep.sum() < 2:
        return {"pro": float(np.mean(pro_vals)), "aupro": float("nan")}
    x = np.concatenate([[0.0], fps[keep], [fpr_limit]])
    y = np.concatenate([[pros[keep][0]], pros[keep], [pros[keep][-1]]])
    _trapz = getattr(np, "trapezoid", None) or np.trapz  # numpy 1.x / 2.x 兼容
    aupro = float(_trapz(y, x) / fpr_limit)
    return {"pro": float(pros[keep].mean()), "aupro": aupro}
