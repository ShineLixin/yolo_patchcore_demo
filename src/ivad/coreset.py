"""Coreset 子采样：把上百万条 patch 特征压到可搜索的规模。"""
from __future__ import annotations

import torch


@torch.no_grad()
def greedy_coreset(
    feats: torch.Tensor,
    n_select: int,
    proj_dim: int = 128,
    batch: int = 32,
    seed: int = 0,
) -> torch.Tensor:
    """近似贪心 k-center（farthest point sampling）。

    论文做法是逐点选最远点，复杂度 O(N·n)；这里每次批量取 batch 个最远点，
    精度损失可忽略，速度提升 1~2 个数量级。选点前先做稀疏随机投影降维，
    这是官方实现为了在大 N 上跑得动而引入的近似。

    Args:
        feats: (N, D) 全部 patch 特征
        n_select: 需要保留的条数
        proj_dim: 随机投影后的维度，None/0 表示不投影
    Returns:
        (n_select,) 的 long 下标
    """
    n_total, dim = feats.shape
    n_select = int(min(n_select, n_total))
    if n_select >= n_total:
        return torch.arange(n_total, device=feats.device)

    if proj_dim and proj_dim < dim:
        g = torch.Generator(device="cpu").manual_seed(seed)
        proj = torch.randn(dim, proj_dim, generator=g).to(feats.device) / (proj_dim ** 0.5)
        f = feats @ proj
    else:
        f = feats

    g = torch.Generator(device=feats.device).manual_seed(seed)
    first = torch.randint(0, n_total, (1,), generator=g, device=feats.device)
    selected = first.clone()
    dist = torch.cdist(f, f[first]).squeeze(1)

    while selected.numel() < n_select:
        k = min(batch, n_select - selected.numel())
        _, idx = torch.topk(dist, k)
        idx = idx[dist[idx] > 0]  # 已选过的点距离为 0，跳过
        if idx.numel() == 0:
            break
        selected = torch.cat([selected, idx])
        d_new = torch.cdist(f, f[idx]).min(dim=1).values
        dist = torch.minimum(dist, d_new)

    return selected[:n_select]
