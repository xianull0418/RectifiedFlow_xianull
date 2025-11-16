import torch
from model import DiT
from ddpm import DDPM
import cv2
import os


def infer_ddpm(
        checkpoint_path,
        img_size=28,
        patch_size=4,
        hidden_size=256,
        depth=6,
        num_heads=8,
        num_classes=10,
        num_timesteps=1000,
        beta_start=1e-4,
        beta_end=0.02,
        num_imgs=5,
        y=None,
        cfg_scale=7.0,
        save_path='./results_ddpm',
        device='cuda'):
    """DiT DDPM模型推理

    Args:
        checkpoint_path (str): 模型路径
        img_size (int, optional): 图像大小，默认值为28。
        patch_size (int, optional): patch大小，默认值为4。
        hidden_size (int, optional): Transformer隐藏层维度，默认值为256。
        depth (int, optional): Transformer层数，默认值为6。
        num_heads (int, optional): 注意力头数，默认值为8。
        num_classes (int, optional): 类别数，默认值为10。
        num_timesteps (int, optional): DDPM扩散步数，默认值为1000。
        beta_start (float, optional): 噪声调度起始值，默认值为1e-4。
        beta_end (float, optional): 噪声调度结束值，默认值为0.02。
        num_imgs (int, optional): 推理一次生成图片数量，默认值为5。
        y (torch.Tensor, optional): 条件生成中的条件标签，维度为[B]，其中B要么与num_imgs相等，要么为1（所有图像依照同一个条件生成）。
        cfg_scale (float, optional): Classifier-free Guidance的缩放因子，默认值为7.0，y如果是None，无论这个值是几都是无条件生成。
        save_path (str, optional): 保存路径，默认值为'./results_ddpm'。
        device (str, optional): 推理设备，默认值为'cuda'。
    """
    os.makedirs(save_path, exist_ok=True)
    
    # 生成一些图片
    # 加载模型
    model = DiT(
        img_size=img_size,
        patch_size=patch_size,
        in_channels=1,
        hidden_size=hidden_size,
        depth=depth,
        num_heads=num_heads,
        num_classes=num_classes,
        learn_sigma=True,  # DDPM通常学习方差
    )
    model.to(device)
    model.eval()

    # 加载DDPM
    ddpm = DDPM(num_timesteps=num_timesteps, beta_start=beta_start, beta_end=beta_end, device=device)

    checkpoint = torch.load(checkpoint_path, map_location=device)
    model.load_state_dict(checkpoint['model'])
    print(f"已加载模型 from {checkpoint_path}")
    print(f"训练轮数: {checkpoint.get('epoch', 'unknown')}")
    print(f"DDPM配置: num_timesteps={num_timesteps}, beta_start={beta_start}, beta_end={beta_end}")

    # 处理条件标签
    if y is not None:
        assert len(y.shape) == 1, 'y must be 1D tensor'
        y_list = y.tolist() if len(y) == num_imgs else [y.item()] * num_imgs
    else:
        y_list = [None] * num_imgs

    # 使用DDPM采样生成图片
    with torch.no_grad():
        for i in range(num_imgs):
            print(f'正在生成第 {i+1}/{num_imgs} 张图片...')
            
            # 准备条件
            y_i = torch.tensor([y_list[i]]).to(device) if y_list[i] is not None else None
            
            # 如果使用CFG，需要包装模型以支持CFG采样
            if y_i is not None and cfg_scale > 0:
                # CFG采样：pred = pred_uncond + cfg_scale * (pred_cond - pred_uncond)
                def model_fn(x, t, y_cond):
                    # 条件预测
                    pred_cond = model(x, t, y_cond)
                    
                    # 无条件预测
                    y_uncond = torch.tensor([num_classes]).to(device)
                    pred_uncond = model(x, t, y_uncond)
                    
                    # CFG组合
                    pred = pred_uncond + cfg_scale * (pred_cond - pred_uncond)
                    return pred
                
                # 使用包装后的模型进行采样
                print(f'  使用CFG采样 (scale={cfg_scale}), 类别={y_list[i]}')
                
                # 手动实现采样循环以支持CFG
                x_t = torch.randn(1, 1, img_size, img_size).to(device)
                timesteps = list(range(num_timesteps))[::-1]
                
                for step_idx, t_val in enumerate(timesteps):
                    if step_idx % 200 == 0:
                        print(f'  采样进度: {step_idx}/{len(timesteps)}')
                    
                    t = torch.tensor([t_val]).to(device).long()
                    
                    # 使用CFG预测噪声
                    pred_noise = model_fn(x_t, t, y_i)
                    
                    # 计算后验均值和方差（手动实现）
                    sqrt_alphas_cumprod_t = ddpm.sqrt_alphas_cumprod[t_val].unsqueeze(0).unsqueeze(-1).unsqueeze(-1)
                    sqrt_one_minus_alphas_cumprod_t = ddpm.sqrt_one_minus_alphas_cumprod[t_val].unsqueeze(0).unsqueeze(-1).unsqueeze(-1)
                    
                    # 恢复x_0
                    pred_x_start = (x_t - sqrt_one_minus_alphas_cumprod_t * pred_noise) / sqrt_alphas_cumprod_t
                    pred_x_start = torch.clamp(pred_x_start, -1.0, 1.0)
                    
                    # 计算后验均值
                    posterior_mean_coef1_t = ddpm.posterior_mean_coef1[t_val].unsqueeze(0).unsqueeze(-1).unsqueeze(-1)
                    posterior_mean_coef2_t = ddpm.posterior_mean_coef2[t_val].unsqueeze(0).unsqueeze(-1).unsqueeze(-1)
                    mean = posterior_mean_coef1_t * pred_x_start + posterior_mean_coef2_t * x_t
                    
                    # 添加噪声（t>0时）
                    if t_val > 0:
                        noise = torch.randn_like(x_t)
                        posterior_variance_t = ddpm.posterior_variance[t_val].unsqueeze(0).unsqueeze(-1).unsqueeze(-1)
                        x_t = mean + torch.sqrt(posterior_variance_t) * noise
                    else:
                        x_t = mean
                
                x_0 = x_t
            else:
                # 标准DDPM采样（无CFG）
                print(f'  使用标准DDPM采样')
                x_0 = ddpm.p_sample_loop(
                    model, 
                    shape=(1, 1, img_size, img_size), 
                    y=y_i,
                    progress=True
                )

            # 后处理：[-1, 1] -> [0, 255]
            x_0 = x_0[0]  # 去掉batch维度
            x_0 = (x_0 + 1.0) / 2.0  # [-1, 1] -> [0, 1]
            x_0 = x_0.clamp(0, 1)
            img = x_0.detach().cpu().numpy()
            img = img[0] * 255
            img = img.astype('uint8')
            
            # 保存图片，如果是条件生成，在文件名中包含标签信息
            if y_list[i] is not None:
                filename = f'{i}_class{y_list[i]}.png'
            else:
                filename = f'{i}.png'
            cv2.imwrite(os.path.join(save_path, filename), img)
            print(f'  已保存: {os.path.join(save_path, filename)}')
    
    print("=" * 80)
    print("推理完成！")
    print("=" * 80)


if __name__ == '__main__':
    # 示例：生成MNIST数字（类别0-9）
    infer_ddpm(
        checkpoint_path='./checkpoints_ddpm/dit_ddpm_0.pth',
        img_size=28,
        patch_size=4,
        hidden_size=256,
        depth=6,
        num_heads=8,
        num_classes=10,
        num_timesteps=1000,
        beta_start=1e-4,
        beta_end=0.02,
        num_imgs=10,
        y=torch.arange(10),  # 生成类别0-9的数字
        cfg_scale=3.0,
        save_path='./results_ddpm',
        device='cuda'
    )

