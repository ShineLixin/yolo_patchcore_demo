"""PatchCore 的特征提取器：ImageNet 预训练 WRN50-2，取 layer2/layer3 拼接。"""
from __future__ import annotations

from typing import Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision


class PatchFeatureExtractor(nn.Module):
    """冻结主干，输出 (B, D, H/8, W/8) 的 patch 特征图。

    三个关键细节（PatchCore 论文 Appendix A）：
    1. 取 block2 与 block3 的输出，而不是最后一层，中层保留更多纹理/结构信息；
    2. 每个位置做 3×3 邻域平均（局部感知），抑制单点噪声；
    3. layer3 上采样到 layer2 的分辨率后按通道拼接，得到 1536 维描述子。
    """

    _CHANNELS = {"layer1": 256, "layer2": 512, "layer3": 1024, "layer4": 2048}

    def __init__(
        self,
        backbone: str = "wide_resnet50_2",
        layers: Sequence[str] = ("layer2", "layer3"),
        pretrained: bool = True,
        pool_kernel: int = 3,
    ) -> None:
        super().__init__()
        if backbone not in ("wide_resnet50_2", "resnet50"):
            raise ValueError(f"不支持的 backbone: {backbone}")
        self.backbone = backbone
        self.layers = list(layers)

        if backbone == "wide_resnet50_2":
            weights = torchvision.models.Wide_ResNet50_2_Weights.IMAGENET1K_V1 if pretrained else None
            net = torchvision.models.wide_resnet50_2(weights=weights)
        else:
            weights = torchvision.models.ResNet50_Weights.IMAGENET1K_V1 if pretrained else None
            net = torchvision.models.resnet50(weights=weights)

        # 切成显式的 stage，避免注册整个模型带来的无用参数
        self.stem = nn.Sequential(net.conv1, net.bn1, net.relu, net.maxpool)
        self.stage1, self.stage2, self.stage3, self.stage4 = (
            net.layer1, net.layer2, net.layer3, net.layer4,
        )
        self.pool = nn.AvgPool2d(pool_kernel, stride=1, padding=pool_kernel // 2)

        for p in self.parameters():
            p.requires_grad_(False)
        self.eval()

        # 探测输出维度（不同 torchvision 版本 WRN 宽度略有差异，实测最稳）
        with torch.no_grad():
            dummy = torch.zeros(1, 3, 64, 64)
            self.out_dim = self(dummy).shape[1]

    @property
    def stride(self) -> int:
        return 8  # layer2 的输出步长

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.stem(x)
        x = self.stage1(x)
        feats = {}
        x = self.stage2(x)
        feats["layer2"] = x
        x = self.stage3(x)
        feats["layer3"] = x
        if "layer4" in self.layers:
            feats["layer4"] = self.stage4(x)

        base = self.pool(feats[self.layers[0]])
        outs = [base]
        for name in self.layers[1:]:
            f = self.pool(feats[name])
            if f.shape[-2:] != base.shape[-2:]:
                f = F.interpolate(f, size=base.shape[-2:], mode="bilinear", align_corners=False)
            outs.append(f)
        return torch.cat(outs, dim=1)

    def embed(self, x: torch.Tensor) -> torch.Tensor:
        """(B,3,S,S) -> (B, S/8*S/8, D) 的 patch 描述子序列。"""
        f = self.forward(x)
        b, d, h, w = f.shape
        return f.permute(0, 2, 3, 1).reshape(b, h * w, d)

    @staticmethod
    def preprocess(images: torch.Tensor) -> torch.Tensor:
        """images 已是 [0,1] 的 RGB 张量，按 ImageNet 统计量归一化。"""
        mean = torch.tensor([0.485, 0.456, 0.406], device=images.device).view(1, 3, 1, 1)
        std = torch.tensor([0.229, 0.224, 0.225], device=images.device).view(1, 3, 1, 1)
        return (images - mean) / std
