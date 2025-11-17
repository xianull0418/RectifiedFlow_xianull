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

## 依赖环境

```bash
torch >= 1.12.0
torchvision
opencv-python
pyyaml
numpy
```


## 参考文献

1. **Rectified Flow**: "Flow Straight and Fast: Learning to Generate and Transfer Data with Rectified Flow" (Liu et al., 2022)
2. **DiT**: "Scalable Diffusion Models with Transformers" (Peebles & Xie, 2023)
3. **DDPM**: "Denoising Diffusion Probabilistic Models" (Ho et al., 2020)
4. **Classifier-free Guidance**: "Classifier-Free Diffusion Guidance" (Ho & Salimans, 2022)

