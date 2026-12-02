# Multi-layer CycleGAN — Virtual H&E Staining

基于 CycleGAN 的多层虚拟 H&E 染色项目，支持双通道（明场 BF + 自发荧光 AF）输入到 RGB H&E 图像的转换。

## 项目结构

Git 保留范围、忽略规则和本地文件说明见 [`docs/REPOSITORY_SCOPE.md`](docs/REPOSITORY_SCOPE.md)。

```
Multi-layer-CycleGAN/
├── models/                     # 模型定义
│   ├── registry.py            # 架构 / 输入类别 / 融合 / 额外损失组合
│   ├── cycle_gan_model.py      # 基础 CycleGAN，单类与 Stack 共用
│   ├── cycle_gan_saliency_model.py # 阈值内容保持
│   ├── cycle_gan_structure_model.py # SPIF 融合，内含结构与强度损失
│   ├── cut_model.py            # CUT / FastCUT，内含 PatchNCE 损失
│   ├── pix2pix_model.py        # 配对监督
│   ├── pix2pix_colorization_model.py # Lab 着色适配
│   ├── test_model.py          # 通用生成器推理
│   ├── template_model.py      # 模型开发模板
│   ├── networks.py             # 生成器 / 判别器 / SPIF 双分支融合网络
│   └── base_model.py           # 抽象基类
├── data/                       # 数据加载
│   ├── dual_channel_dataset.py # 双通道数据集（BF + AF 配对）
│   └── unaligned_dataset.py    # 标准非配对数据集
├── options/                    # 命令行参数配置
├── util/                       # 工具函数（可视化、DDP 等）
├── training/train.py           # 模块化统一训练入口
├── inference/infer.py          # 模块化统一推理入口
├── launch_gui.py               # 图形化训练 / 推理控制台
└── tool/                       # 辅助工具脚本
    ├── patch_generate_multi_mode.py  # 滑窗切块
    ├── patch_stitching.py            # 图像拼接
    ├── visualize_content_loss.py     # SPIF 内容损失可视化
    ├── auto_freq_filter.py           # 频域滤波
    ├── img_registrating_pair.py      # 成对图像配准（依赖 series 模块）
    ├── color_normalization.py        # 颜色归一化
    ├── threshold_seg.py              # 阈值分割
    └── ...
```

## 核心特性

### 1. SPIF V2 生成器（SPIFV2Generator）

`--model cycle_gan_dual_fusion_structure --spif_version v2` 使用单阶段空间—通道竞争融合结构：

```
BF → 独立编码器 ─┐
                  ├→ H/2 竞争式融合 → 共享下采样 → ResNet → 跳连解码 → H&E
AF → 独立编码器 ─┘
```

- **单阶段竞争融合**：在 `H/2` 联合空间权重与通道权重，BF/AF 权重互补归一化，可在局部区域抑制不可靠模态
- **共享语义编码**：融合结果经共享下采样进入 `H/4` ResNet 主干，避免从已融合特征重复构造并再次融合两条高度相关的分支
- **结构跳连**：`H/2` 融合特征直接参与解码，减少细边缘经过瓶颈后的损失
- **改进反向生成器**：共享 H&E 编码和低分辨率语义，从 `H/2` 开始使用独立 BF/AF 解码器
- **两个明确版本**：`--spif_version v1` 为通道融合，`v2` 为通道—空间融合；Stack 由独立组合选择，不是版本参数。

### 2. SPIF 模型

SPIF（Structure-Preserving Image Fusion）在标准 CycleGAN 基础上添加了 **结构保持损失** 与 **跨通道特征融合**：

- 只在原始图像分辨率计算逐通道 Sobel 梯度幅值，通过加权算术平均融合，专门约束细微结构
- 梯度不做逐图 RMS 归一化，避免将近均匀背景中的微弱噪声放大为强结构
- 使用反射填充避免随机裁剪边界产生人工梯度
- 强度项沿用原论文的通道均值与 21×21 Gaussian 低通，在 8×8 粗网格上最小化 `1−ρ`，以较软的方向性监督维持大块组织的明暗分布，不回归具体亮度值
- 梯度与强度使用独立的前置余弦衰减：默认分别在总 epoch 的 10% 和 2.5% 处归零；前者负责细微结构，后者只在最初期引导粗粒度明暗布局并避免前景/背景反转

### 3. 双通道数据集

`DualChannelDataset` 从数据集根目录下的 BF、AF 子目录加载同名文件，对两张图像施加相同的空间变换以保证像素级对齐，最终堆叠为 `(2, H, W)` 张量。训练时从 `trainB` 读取 H&E 图块。

界面和命令行的 `--dataroot` 使用同一布局。
```
dataroot/
├── trainA_BF/    # 明场图像
├── trainA_AF/    # 自发荧光图像（与 BF 同名）
├── trainB/       # H&E RGB 图像
├── testA_BF/     # 测试集明场
└── testA_AF/     # 测试集自发荧光
```

## 快速开始

### 图形界面

```bash
python launch_gui.py
```

界面通过“架构、输入类别、融合策略、额外损失”四项联动选择组合。在“必要配置”选择数据集根目录后，界面会列出当前模式实际读取的子目录。
使用说明见 [`docs/GUI_CN.md`](docs/GUI_CN.md)，目录与新旧命名映射见 [`models/README.md`](models/README.md)。

### 组织分割训练与检验

Windows 下双击 [launch_segmentation_gui.py](launch_segmentation_gui.py)，或运行 `python launch_segmentation_gui.py`，默认打开「分割检验」。点击「分割训练」即可配置并开始训练。可以随时切换页签，训练会继续运行，已显示的检验结果会保留。

在「分割训练」选择图像域、目录结构和数据集根目录。每次训练一个域的 DeepLab v3+。训练结束后点击「检验本次最佳权重」可将本次的 `best.pth` 带入检验页。

| 目录结构 | 端面灰度（A） | H&E 彩色（B） |
| --- | --- | --- |
| 单域分割数据集 | `images/` 和 `masks/` | `images/` 和 `masks/` |
| 虚拟染色标签输入 | `trainA/` 和 `trainA_masks/` | `trainB/` 和 `trainB_masks/` |

两种结构都从所选根目录读取 `label_map.json`。例如，前景只有骨组织时可写为 `{"background": 0, "label_ids": [1], "label_names": ["bone"]}`。多类组织按 ID 从 1 连续编号，两个域保持相同顺序。每张图像对应相同相对路径、同主文件名的 PNG 标签，尺寸一致。掩膜像素存类别 ID，255 表示忽略。每个域内的图块主文件名须唯一，方便复用训练划分。

对于已经统一到 0.2675 μm/px 的 1024×1024 图块，选择默认的“原尺度随机裁剪”，裁剪边长填 256，与虚拟染色的 `preprocess=crop`、`crop_size=256`、`semantic_downsample=1` 对应。还可选择“整图缩放”或“先缩放再随机裁剪”。图像与标签共用裁剪位置，标签缩放始终使用最近邻。裁剪模式的验证集对每张图使用一个固定位置。

可设置初始权重、训练轮数、批大小、学习率、随机种子、验证比例和 CPU/CUDA 设备。训练日志按轮显示损失和验证集前景 mIoU。输出目录留空时，每次在 `checkpoints/tissue/` 新建运行目录。前景 mIoU 最高的权重保存为 `best.pth`，各轮指标保存在 `history.json`，按图块随机划分的名单保存在 `split.json`。初始权重只用于初始化模型，新一轮训练重新建立优化器。

#### 分割检验

在「分割检验」选择一张端面灰度图或 H&E 图，确认对应域的分割权重 `best.pth`，点击「运行分割」。

检验窗口读取权重记录的采样方式。原尺度裁剪权重按训练窗口重叠分块。先缩放再裁剪的权重先将图像缩放至训练指定的边长，再分块。重叠区取更靠近块中心的预测。整图缩放权重在缩放后的图像上做一次预测。类别图以最近邻还原到原图尺寸。三个视图同步显示原图、预测类别和叠加结果，点击同一组织位置可查看 256 × 256 像素局部。

选择 `images` 中的图片会自动匹配相邻 `masks` 目录中的同名 PNG，也可以手动更换或清除人工标签。有标签时可对照人工标注，并查看单图逐类 IoU、Dice 和前景 mIoU。导出的 PNG 保存原图尺寸和原始类别 ID。

### 训练

多项对比与消融实验可以通过 `training/experiment_queue.py` 选择并顺序执行，
完整 SPIF 排在最后，已完成任务自动跳过。用法见 [顺序实验训练](docs/EXPERIMENT_QUEUE_CN.md)。

```bash
# SPIF 模型（推荐用于双通道虚拟染色）
python training/train.py \
    --dataroot ./datasets/mouse_kidney_dual_BF_AF_HE \
    --name mouse_kidney_dual_BF_AF_HE_v2 \
    --model cycle_gan_dual_fusion_structure \
    --spif_version v2 \
    --dataset_mode dual_channel \
    --input_nc 2 \
    --output_nc 3 \
    --lambda_identity 0 \
    --batch_size 8 \
    --n_epochs 100 \
    --load_size 286 \
    --crop_size 256

# 标准 CycleGAN（单通道 / RGB）
python training/train.py \
    --dataroot ./datasets/maps \
    --name maps_cyclegan \
    --model cycle_gan_single_none_base \
    --input_nc 3 \
    --output_nc 3
```

### 测试

```bash
python inference/infer.py \
    --dataroot <test_data_path> \
    --name mouse_kidney_dual_BF_AF_HE_v2 \
    --model test \
    --source_model cycle_gan_dual_fusion_structure \
    --model_suffix _A \
    --dataset_mode dual_channel \
    --spif_version v2 \
    --input_nc 2 \
    --output_nc 3 \
    --no_dropout \
    --preprocess none \
    --epoch latest
```

已训练的实验可用 [inference/stitch_queue.py](inference/stitch_queue.py) 顺序推理，
再调用 tool/patch_stitching.py 按坐标拼接。大图校验通过后自动清理该实验的临时生成图块。
例如（Windows，仓库根目录执行）：

    .\.venv\Scripts\python.exe inference\stitch_queue.py --config runs\lung_12_once\queue_config.json --input "C:\Users\30927\Desktop\img_histology\stain_lung\inference" --output results\lung_12_once_epoch200 --epoch 200 --run

不带 --run 时只检查并列出计划；中断后原命令增加 --resume。
已完成且校验通过的实验会跳过；--select C01 C10 可选择子集（使用单独的输出目录）。
输入须包含同名配对的 testA_BF/ 和 testA_AF/，图块名含 patch_y..._x...。
程序使用原始尺寸、无翻转、eval 模式和 Hann 重叠融合，大图边界按图块坐标范围推断。
stitched/ 保存最终 PNG，inference_state.json 记录进度，inference_plan.json 保存参数与数据/权重摘要。
拼接失败时保留临时图块用于恢复，成功后仅清理本次输出目录的 .patches/<实验ID>/。

## 关键参数

固定 SCCF 的损失消融可使用 `training/loss_ablation_queue.py`：默认依次执行
40 次五轮短跑和 21 次完整训练。支持独立损失系数、恒定/衰减模式、固定诊断预览和
CycleGAN 默认计算设置及仅保存网络权重。操作与输出说明见 [损失消融队列](docs/LOSS_ABLATION_QUEUE_CN.md)。

| 参数 | 默认值 | 说明 |
|------|--------|------|
| `--model` | `cycle_gan_single_none_base` | 架构_类别_融合_额外损失，仅支持注册组合 |
| `--dataset_mode` | `unaligned` | 数据集模式：`dual_channel` / `unaligned` / `aligned` |
| `--input_nc` | `3` | 输入通道数：`2`=双通道 BF+AF, `3`=RGB, `1`=灰度 |
| `--output_nc` | `3` | 输出通道数 |
| `--netG` | `resnet_9blocks` | SPIF 根据 `--spif_version` 自动选择对应的前向和反向生成器 |
| `--spif_version` | `v2` | `v1`=通道融合，`v2`=通道—空间融合；仅 Fusion 组合使用 |
| `--lambda_A/B` | `10.0` | 循环一致性损失权重 |
| `--lambda_identity` | `0.5` | 身份映射损失权重（input_nc ≠ output_nc 时自动禁用） |
| `--lambda_content` | `1.0` | 旧系数模式的 SP loss 总倍率；显式独立系数会覆盖该模式 |
| `--lambda_sp` | `1.0` | SPIF 结构保持损失的初始强度 |
| `--lambda_intensity` | `0.5` | 粗粒度组织明暗分布项相对权重 |
| `--grad_channel_weights` | 等权 | BF/AF 在梯度融合及强度通道均值中的权重，例如 `0.5 0.5` |
| `--sp_grad_decay_fraction` | `0.1` | 原尺寸细微结构梯度引导的总 epoch 比例 |
| `--sp_intensity_decay_fraction` | `0.025` | 粗粒度组织明暗分布引导的总 epoch 比例，应短于梯度窗口 |
| `--intensity_pool_size` | `8` | 粗粒度强度相关性使用的网格尺寸 |
| `--gan_mode` | `lsgan` | GAN 目标函数：`lsgan` / `vanilla` / `wgangp` |
| `--norm` | `instance` | 归一化层：`instance` / `batch` / `syncbatch` / `none` |

## 辅助工具

`tool/` 目录提供了完整的图像预处理和后处理工具链：

- **patch_generate_multi_mode.py** — 大图滑窗切块，支持多种采样模式
- **patch_stitching.py** — 将推理结果拼接回大图
- **visualize_content_loss.py** — SPIF 内容损失中间结果可视化
- **auto_freq_filter.py** — 自动频域滤波去噪
- **img_registrating_pair.py** — 成对图像刚性/弹性配准，依赖同目录的 `img_registrating_series.py`
- **color_normalization.py** — H&E 颜色归一化

## 依赖

- Python 3.8+
- PyTorch 2.0+
- torchvision
- numpy, PIL, opencv-python
- visdom（可视化）
- dominate（HTML 结果页面）

## 参考

- [CycleGAN: Unpaired Image-to-Image Translation (Zhu et al., ICCV 2017)](https://arxiv.org/abs/1703.10593)
- [pytorch-CycleGAN-and-pix2pix](https://github.com/junyanz/pytorch-CycleGAN-and-pix2pix) — 本项目的基础代码框架
