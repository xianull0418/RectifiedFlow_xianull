# Rectified Flow with DiT (Diffusion Transformer)

本项目实现了基于 DiT (Diffusion Transformer) 架构的图像生成模型，支持两种训练方式：
1. **Rectified Flow** - 基于流匹配的快速采样方法
2. **DDPM** - 传统的去噪扩散概率模型

## 项目结构

```
.
├── model.py              # DiT模型实现（PatchEmbed, DiTBlock, DiT）
├── rectified_flow.py     # Rectified Flow实现
├── ddpm.py              # DDPM实现
├── train.py             # Rectified Flow训练脚本
├── train_dit.py         # DDPM训练脚本
├── infer.py             # Rectified Flow推理脚本
├── infer_ddpm.py        # DDPM推理脚本
└── config/
    ├── train_config.yaml      # RF训练配置
    └── train_ddpm_config.yaml # DDPM训练配置
```

## DiT 模型架构

DiT (Diffusion Transformer) 是一种基于 Transformer 的扩散模型架构，相比传统的 UNet：
- 使用 **Patch Embedding** 将图像分块处理
- 采用 **Self-Attention** 机制捕获全局依赖
- 使用 **AdaLN (Adaptive Layer Normalization)** 融合时间步和条件信息
- 支持 **Classifier-free Guidance** 进行条件生成

### 模型配置参数

| 参数 | 说明 | 推荐值 |
|------|------|--------|
| `img_size` | 图像大小 | 28 (MNIST) |
| `patch_size` | Patch大小 | 4 |
| `hidden_size` | Transformer隐藏维度 | 128(小) / 256(中) / 512(大) |
| `depth` | Transformer层数 | 4(小) / 6(中) / 12(大) |
| `num_heads` | 注意力头数 | 8 |
| `mlp_ratio` | MLP隐藏层比例 | 4.0 |

## 使用方法

### 1. Rectified Flow 训练（推荐，采样速度快）

```bash
# 修改配置文件 config/train_config.yaml
python train.py
```

**优点**：
- 采样速度快（10-50步即可获得高质量结果）
- 训练稳定
- 直接学习速度场

**配置示例**：
```yaml
# config/train_config.yaml
img_size: 28
patch_size: 4
hidden_size: 256
depth: 6
num_heads: 8
epochs: 20
batch_size: 128
lr: 1.0e-4
use_cfg: True  # 启用Classifier-free Guidance
device: 'cuda'
```

### 2. DDPM 训练（传统方法）

```bash
# 修改配置文件 config/train_ddpm_config.yaml
python train_dit.py
```

**优点**：
- 理论完善，性能稳定
- 支持多种采样策略

**缺点**：
- 采样速度慢（需要1000步）

**配置示例**：
```yaml
# config/train_ddpm_config.yaml
img_size: 28
patch_size: 4
hidden_size: 256
depth: 6
num_heads: 8
num_timesteps: 1000  # DDPM扩散步数
beta_start: 0.0001
beta_end: 0.02
epochs: 20
batch_size: 128
lr: 1.0e-4
use_cfg: True
device: 'cuda'
```

### 3. 推理生成图片

#### Rectified Flow 推理：
```bash
python infer.py
```

或在代码中调用：
```python
from infer import infer
import torch

infer(
    checkpoint_path='./checkpoints/dit_0.pth',
    img_size=28,
    patch_size=4,
    hidden_size=256,
    depth=6,
    num_heads=8,
    step=50,  # 采样步数，10-50步即可
    num_imgs=10,
    y=torch.arange(10),  # 生成类别0-9的数字
    cfg_scale=3.0,  # CFG强度
    save_path='./results',
    device='cuda'
)
```

#### DDPM 推理：
```bash
python infer_ddpm.py
```

或在代码中调用：
```python
from infer_ddpm import infer_ddpm
import torch

infer_ddpm(
    checkpoint_path='./checkpoints_ddpm/dit_ddpm_0.pth',
    img_size=28,
    patch_size=4,
    hidden_size=256,
    depth=6,
    num_heads=8,
    num_timesteps=1000,  # DDPM需要完整的1000步
    num_imgs=10,
    y=torch.arange(10),
    cfg_scale=3.0,
    save_path='./results_ddpm',
    device='cuda'
)
```

## Classifier-free Guidance (CFG)

CFG 是一种强大的条件生成技术，可以显著提升生成质量：

**训练时**：
- 设置 `use_cfg: True`
- 模型会随机dropout一部分标签（10%概率），学习条件生成和无条件生成

**推理时**：
- 使用 CFG 公式：`pred = pred_uncond + cfg_scale * (pred_cond - pred_uncond)`
- `cfg_scale` 推荐值：1.0-7.0
  - 值越大，生成结果越符合条件，但可能失去多样性
  - 值越小，多样性越高，但条件控制越弱

## 性能对比

| 方法 | 采样步数 | 训练速度 | 生成质量 | 推荐场景 |
|------|---------|---------|---------|---------|
| **Rectified Flow** | 10-50 | 快 | 高 | 生产环境、实时应用 |
| **DDPM** | 1000 | 慢 | 高 | 研究、高质量生成 |

## 模型参数量参考

以 MNIST (28x28) 为例：

| 配置 | hidden_size | depth | 参数量 | 显存占用 |
|------|-------------|-------|--------|---------|
| 小型 | 128 | 4 | ~0.5M | ~1GB |
| 中型 | 256 | 6 | ~3M | ~3GB |
| 大型 | 512 | 12 | ~20M | ~8GB |

## 依赖环境

```bash
torch >= 1.12.0
torchvision
opencv-python
pyyaml
numpy
```

## 主要改进

相比原始 UNet 实现：
1. ✅ 使用 DiT 架构，全局感受野
2. ✅ 支持 Classifier-free Guidance
3. ✅ 同时支持 Rectified Flow 和 DDPM 训练
4. ✅ 更灵活的配置系统
5. ✅ 更好的模型可扩展性

## 参考文献

1. **Rectified Flow**: "Flow Straight and Fast: Learning to Generate and Transfer Data with Rectified Flow" (Liu et al., 2022)
2. **DiT**: "Scalable Diffusion Models with Transformers" (Peebles & Xie, 2023)
3. **DDPM**: "Denoising Diffusion Probabilistic Models" (Ho et al., 2020)
4. **Classifier-free Guidance**: "Classifier-Free Diffusion Guidance" (Ho & Salimans, 2022)

## 作者

- 原始实现：xianull
- DiT改进：基于论文和社区最佳实践
