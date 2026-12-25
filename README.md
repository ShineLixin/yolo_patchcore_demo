# 工业视觉缺陷检测 Demo：YOLO + PatchCore + PyTorch

一个可直接跑通的产线级缺陷检测 demo，两段式：

```
相机图像 ──> YOLO26-seg（找工件 + 出实例 mask）──> 按 mask 裁剪对齐 ──> PatchCore（判异常 + 出热力图）──> OK / NG
```

- **YOLO 负责“在哪里”**：多目标、复杂背景、位姿变化，用少量标注训练。
- **PatchCore 负责“有没有问题”**：只用良品建特征记忆库，缺陷样本一张都不用，未知缺陷也能检出。
- **对齐是两者之间的桥**：PatchCore 没有位姿/尺度不变性，裁剪规则训练与推理必须一致，这也是本 demo 最重要的一课。

## 目录

```
scripts/
  01_prepare_roi.py     MVTec 原图 -> 对齐 ROI 数据集（train/val/test + 前景 mask + 像素真值）
  02_synth_scenes.py    ROI -> 复杂背景多目标场景图 + 自动生成 YOLO bbox / 多边形标注
  03_train_yolo.py      训练/验证 YOLO 检测或分割
  04_build_bank.py      PatchCore 建库 + 阈值标定（ROI 级 + 系统级）
  05_eval_pipeline.py   端到端评估：漏检率 / 过杀率 / AUROC / AUPRO / 消融
  06_infer.py           单图或目录推理，输出标注图与 JSON
  07_export.py          ONNX/TensorRT 导出 + 耗时基准
src/ivad/
  features.py           WRN50-2 中层特征提取（layer2+layer3 拼接，1536 维）
  coreset.py            贪心 k-center 子采样
  patchcore.py          记忆库构建、kNN 打分、异常图、存取
  pipeline.py           YOLO + PatchCore 端到端封装
  metrics.py            漏检率/过杀率/AUROC/PRO-AUPRO/rule of three
  utils.py              letterbox、Otsu 前景、热力图
tests/
  smoke_test.py         不用下载任何数据集，30 秒验证算法链路
  make_fake_dataset.py  生成假 MVTec 目录，用于验证脚本
```

## 快速开始

```bash
conda create -n ivad python=3.10 -y && conda activate ivad
pip install torch==2.4.1 torchvision==0.19.1 --index-url https://download.pytorch.org/whl/cu121
pip install -r requirements.txt

# 0) 先验证环境（不需要数据集，约 30 秒）
python tests/smoke_test.py

# 1) 数据：从 https://www.mvtec.com/research-teaching/datasets/mvtec-ad 下载，解压到 data/raw/mvtec/<category>/
python scripts/01_prepare_roi.py --category metal_nut

# 2) 合成复杂背景场景（真产线背景图放 data/backgrounds/ 效果更好）
python scripts/02_synth_scenes.py --category metal_nut --train 300 --val 60 --test 200

# 3) 训练 YOLO（首次运行自动下载 yolo26s-seg.pt）
python scripts/03_train_yolo.py --task segment --model yolo26s-seg.pt --epochs 100

# 4) 建 PatchCore 记忆库 + 标定阈值（--calib-images/--yolo 用于系统级标定）
python scripts/04_build_bank.py --category metal_nut \
    --calib-images data/det/images/val --yolo runs/det/segment_yolo26s-seg/weights/best.pt

# 5) 评估
python scripts/05_eval_pipeline.py --category metal_nut \
    --yolo runs/det/segment_yolo26s-seg/weights/best.pt            # 完整链路
python scripts/05_eval_pipeline.py --category metal_nut --no-yolo --tag no_yolo   # 消融

# 6) 推理出图
python scripts/06_infer.py --category metal_nut --source samples/ \
    --yolo runs/det/segment_yolo26s-seg/weights/best.pt --save runs/demo
```

## 参考结果（合成数据，非真实产线）

100 张测试图（50 良品 / 50 缺陷），2 核 CPU 无 GPU：

| 方案 | image AUROC | pixel AUROC | AUPRO | 漏检率 | 过杀率 | 单张耗时 |
|---|---|---|---|---|---|---|
| 整图直接送 PatchCore | 0.472 | 0.462 | 0.003 | 0% | 100% | 157 ms |
| YOLO 裁剪 + PatchCore | 0.930 | 0.961 | 0.877 | 8% | 12% | 393 ms |

**同一模型换个阈值**：ROI 级阈值 3.30、系统级阈值 10.43；用 3.30 上线，过杀率 100%。
阈值必须落在“和线上完全一致的推理形态”上标定。

## 三个最容易踩的坑

1. **训练图和推理图的裁剪规则不一致** → 分数分布整体平移，阈值失效。统一用 letterbox + 同一 margin。
2. **位姿变化不做对齐** → 旋转 20° 就是“异常”。用 seg mask 主轴角度做仿射对齐，或把治具公差控制在 ±10° 内。
3. **用 ROI 级良品标阈值** → 线上过杀爆炸。阈值必须在全链路（YOLO→裁剪→PatchCore）的良品场景图上标定，且样本量 ≥300 张才能谈 1% 过杀。

## 数据与权重来源

- MVTec AD：https://www.mvtec.com/research-teaching/datasets/mvtec-ad （CC BY-NC-SA 4.0，仅限非商业）
- VisA：https://github.com/amazon-science/spot-diff
- Real-IAD：https://realiad4ad.github.io/Real-IAD/
- NEU-DET：http://faculty.neu.edu.cn/songkechen/zh_CN/zdylm/263270/list/index.htm
- YOLO 权重：Ultralytics 首次运行自动下载（yolo26n/s/m-seg.pt）
- PatchCore 主干：torchvision `wide_resnet50_2` ImageNet 权重，自动下载到 `~/.cache/torch`

## 许可

代码 MIT。数据集各自遵循原始许可，MVTec AD / VisA 均为非商业用途。
