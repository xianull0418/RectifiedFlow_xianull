import torch
import os
import yaml
from torchvision.datasets import MNIST
from torchvision.transforms import ToTensor, Compose, Normalize
from torch.utils.data import DataLoader
from model import DiT
from torch.optim import Adam, AdamW
from torch.optim.lr_scheduler import StepLR, CosineAnnealingLR
from ddpm import DDPM


def train_ddpm(config):
    """使用DDPM训练DiT模型

    Args:
        config (dict): yaml配置文件，包含以下参数：
            # DiT模型参数
            img_size (int, optional): 图像大小，默认值为28。
            patch_size (int, optional): patch大小，默认值为4。
            hidden_size (int, optional): Transformer隐藏层维度，默认值为256。
            depth (int, optional): Transformer层数，默认值为6。
            num_heads (int, optional): 注意力头数，默认值为8。
            mlp_ratio (float, optional): MLP隐藏层维度比例，默认值为4.0。
            num_classes (int, optional): 类别数，默认值为10。
            learn_sigma (bool, optional): 是否学习方差，默认值为True（DDPM推荐）。
            
            # DDPM参数
            num_timesteps (int, optional): 扩散步数，默认值为1000。
            beta_start (float, optional): 噪声调度起始值，默认值为1e-4。
            beta_end (float, optional): 噪声调度结束值，默认值为0.02。
            
            # 训练参数
            epochs (int, optional): 训练轮数，默认值为10。
            batch_size (int, optional): 批大小，默认值为128。
            lr (float, optional): 学习率，默认值为1e-4。
            weight_decay (float, optional): 权重衰减，默认值为0.0。
            lr_scheduler (str, optional): 学习率调度器，可选'step'或'cosine'，默认值为'cosine'。
            lr_adjust_epoch (int, optional): 学习率调整轮数（用于StepLR），默认值为50。
            batch_print_interval (int, optional): batch打印信息间隔，默认值为100。
            checkpoint_save_interval (int, optional): checkpoint保存间隔(单位为epoch)，默认值为1。
            save_path (str, optional): 模型保存路径，默认值为'./checkpoints_ddpm'。
            use_cfg (bool, optional): 是否使用Classifier-free Guidance训练条件生成模型，默认值为True。
            device (str, optional): 训练设备，默认值为'cuda'。

    """
    # 读取yaml配置文件
    config = yaml.load(open(config, 'r'), Loader=yaml.FullLoader)
    
    # DiT模型参数
    img_size = config.get('img_size', 28)
    patch_size = config.get('patch_size', 4)
    hidden_size = config.get('hidden_size', 256)
    depth = config.get('depth', 6)
    num_heads = config.get('num_heads', 8)
    mlp_ratio = config.get('mlp_ratio', 4.0)
    num_classes = config.get('num_classes', 10)
    learn_sigma = config.get('learn_sigma', True)
    
    # DDPM参数
    num_timesteps = config.get('num_timesteps', 1000)
    beta_start = config.get('beta_start', 1e-4)
    beta_end = config.get('beta_end', 0.02)
    
    # 训练参数
    epochs = config.get('epochs', 10)
    batch_size = config.get('batch_size', 128)
    lr = config.get('lr', 1e-4)
    weight_decay = config.get('weight_decay', 0.0)
    lr_scheduler_type = config.get('lr_scheduler', 'cosine')
    lr_adjust_epoch = config.get('lr_adjust_epoch', 50)
    batch_print_interval = config.get('batch_print_interval', 100)
    checkpoint_save_interval = config.get('checkpoint_save_interval', 1)
    save_path = config.get('save_path', './checkpoints_ddpm')
    use_cfg = config.get('use_cfg', True)
    device = config.get('device', 'cuda')

    print("=" * 80)
    print("使用DDPM训练DiT模型")
    print("=" * 80)

    # 数据集加载
    # 把PIL转为tensor，并归一化到[-1, 1]（DDPM通常使用这个范围）
    transform = Compose([
        ToTensor(),
        Normalize((0.5,), (0.5,))  # [0, 1] -> [-1, 1]
    ])

    dataset = MNIST(
        root='./data',
        train=True,
        download=True,
        transform=transform)
    dataloader = DataLoader(dataset, batch_size=batch_size, shuffle=True)

    # 模型加载 - DiT
    model = DiT(
        img_size=img_size,
        patch_size=patch_size,
        in_channels=1,
        hidden_size=hidden_size,
        depth=depth,
        num_heads=num_heads,
        mlp_ratio=mlp_ratio,
        num_classes=num_classes,
        learn_sigma=learn_sigma,
    )
    model.to(device)
    
    # 打印模型信息
    total_params = sum(p.numel() for p in model.parameters())
    print(f"DiT模型总参数量: {total_params:,}")
    print(f"模型配置: img_size={img_size}, patch_size={patch_size}, hidden_size={hidden_size}, depth={depth}, num_heads={num_heads}")
    print(f"DDPM配置: num_timesteps={num_timesteps}, beta_start={beta_start}, beta_end={beta_end}")

    # 优化器加载 - AdamW
    optimizer = AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)

    # 学习率调整
    if lr_scheduler_type == 'step':
        scheduler = StepLR(optimizer, step_size=lr_adjust_epoch, gamma=0.1)
    else:  # cosine
        scheduler = CosineAnnealingLR(optimizer, T_max=epochs, eta_min=1e-6)

    # DDPM加载
    ddpm = DDPM(num_timesteps=num_timesteps, beta_start=beta_start, beta_end=beta_end, device=device)

    # 记录训练时候每一轮的loss
    loss_list = []

    # 一些文件夹提前创建
    os.makedirs(save_path, exist_ok=True)

    # 训练循环
    for epoch in range(epochs):
        model.train()
        epoch_loss = 0.0
        num_batches = 0
        
        for batch, data in enumerate(dataloader):
            x_0, y = data  # x_0原始图像，y是标签，用于CFG
            x_0 = x_0.to(device)
            y = y.to(device)
            
            # 随机采样时间步 [0, T-1]
            t = torch.randint(0, num_timesteps, (x_0.size(0),), device=device).long()

            optimizer.zero_grad()

            # 计算训练loss
            if use_cfg:
                loss = ddpm.training_loss(model, x_0, t, y)
            else:
                loss = ddpm.training_loss(model, x_0, t, y=None)

            loss.backward()
            optimizer.step()

            if batch % batch_print_interval == 0:
                print(f'[Epoch {epoch}/{epochs}] [batch {batch}] loss: {loss.item():.6f}, lr: {scheduler.get_last_lr()[0]:.6e}')

            loss_list.append(loss.item())
            epoch_loss += loss.item()
            num_batches += 1

        scheduler.step()
        
        # 打印每个epoch的平均loss
        avg_epoch_loss = epoch_loss / num_batches
        print(f'[Epoch {epoch}/{epochs}] 平均loss: {avg_epoch_loss:.6f}')

        if epoch % checkpoint_save_interval == 0 or epoch == epochs - 1 or epoch == 0:
            # 第一轮也保存一下，快速测试用
            # 保存模型
            save_dict = dict(
                model=model.state_dict(),
                optimizer=optimizer.state_dict(),
                scheduler=scheduler.state_dict(),
                epoch=epoch,
                loss_list=loss_list,
                config=config
            )
            torch.save(save_dict,
                       os.path.join(save_path, f'dit_ddpm_{epoch}.pth'))
            print(f'模型已保存到: {os.path.join(save_path, f"dit_ddpm_{epoch}.pth")}')

    print("=" * 80)
    print("训练完成！")
    print("=" * 80)


if __name__ == '__main__':
    train_ddpm(config='./config/train_ddpm_config.yaml')

