import torch
import torch.nn as nn
import numpy as np


class DDPM:
    """
    Denoising Diffusion Probabilistic Model (DDPM)
    
    DDPM定义了一个前向扩散过程和反向去噪过程：
    - 前向过程：逐步向数据添加高斯噪声 x_0 -> x_1 -> ... -> x_T
    - 反向过程：使用神经网络逐步去噪 x_T -> x_{T-1} -> ... -> x_0
    
    参考论文: "Denoising Diffusion Probabilistic Models" (Ho et al., 2020)
    """
    
    def __init__(self, num_timesteps=1000, beta_start=1e-4, beta_end=0.02, device='cuda'):
        """
        初始化DDPM
        
        Args:
            num_timesteps: 扩散步数T
            beta_start: 噪声调度的起始值
            beta_end: 噪声调度的结束值
            device: 设备
        """
        self.num_timesteps = num_timesteps
        self.device = device
        
        # 定义beta调度（线性调度）
        self.betas = torch.linspace(beta_start, beta_end, num_timesteps).to(device)
        
        # 计算alpha相关的量
        self.alphas = 1.0 - self.betas
        self.alphas_cumprod = torch.cumprod(self.alphas, dim=0)
        self.alphas_cumprod_prev = torch.cat([torch.tensor([1.0]).to(device), self.alphas_cumprod[:-1]])
        
        # 计算用于前向扩散和反向采样的系数
        self.sqrt_alphas_cumprod = torch.sqrt(self.alphas_cumprod)
        self.sqrt_one_minus_alphas_cumprod = torch.sqrt(1.0 - self.alphas_cumprod)
        
        # 计算用于后验分布 q(x_{t-1} | x_t, x_0) 的系数
        self.posterior_variance = self.betas * (1.0 - self.alphas_cumprod_prev) / (1.0 - self.alphas_cumprod)
        self.posterior_log_variance_clipped = torch.log(torch.clamp(self.posterior_variance, min=1e-20))
        self.posterior_mean_coef1 = self.betas * torch.sqrt(self.alphas_cumprod_prev) / (1.0 - self.alphas_cumprod)
        self.posterior_mean_coef2 = (1.0 - self.alphas_cumprod_prev) * torch.sqrt(self.alphas) / (1.0 - self.alphas_cumprod)
    
    def q_sample(self, x_start, t, noise=None):
        """
        前向扩散过程：给定x_0和时间步t，采样x_t
        
        q(x_t | x_0) = N(x_t; sqrt(alpha_cumprod_t) * x_0, (1 - alpha_cumprod_t) * I)
        
        Args:
            x_start: 原始数据 x_0, shape [B, C, H, W]
            t: 时间步, shape [B]
            noise: 噪声（可选），如果为None则采样新噪声
            
        Returns:
            x_t: 加噪后的数据
            noise: 使用的噪声（用于训练时计算loss）
        """
        if noise is None:
            noise = torch.randn_like(x_start)
        
        sqrt_alphas_cumprod_t = self.sqrt_alphas_cumprod[t]
        sqrt_one_minus_alphas_cumprod_t = self.sqrt_one_minus_alphas_cumprod[t]
        
        # 扩展维度以匹配输入shape
        while len(sqrt_alphas_cumprod_t.shape) < len(x_start.shape):
            sqrt_alphas_cumprod_t = sqrt_alphas_cumprod_t.unsqueeze(-1)
            sqrt_one_minus_alphas_cumprod_t = sqrt_one_minus_alphas_cumprod_t.unsqueeze(-1)
        
        # x_t = sqrt(alpha_cumprod_t) * x_0 + sqrt(1 - alpha_cumprod_t) * noise
        x_t = sqrt_alphas_cumprod_t * x_start + sqrt_one_minus_alphas_cumprod_t * noise
        
        return x_t, noise
    
    def p_mean_variance(self, model, x_t, t, y=None, clip_denoised=True):
        """
        计算反向过程的均值和方差 p(x_{t-1} | x_t)
        
        Args:
            model: 去噪模型，预测噪声
            x_t: 当前时刻的数据
            t: 当前时间步
            y: 条件标签（可选）
            clip_denoised: 是否将去噪后的数据裁剪到[-1, 1]
            
        Returns:
            mean: 后验均值
            variance: 后验方差
            log_variance: 后验log方差
        """
        # 模型预测噪声
        pred_noise = model(x_t, t, y)
        
        # 从x_t和预测的噪声恢复x_0
        sqrt_alphas_cumprod_t = self.sqrt_alphas_cumprod[t]
        sqrt_one_minus_alphas_cumprod_t = self.sqrt_one_minus_alphas_cumprod[t]
        
        while len(sqrt_alphas_cumprod_t.shape) < len(x_t.shape):
            sqrt_alphas_cumprod_t = sqrt_alphas_cumprod_t.unsqueeze(-1)
            sqrt_one_minus_alphas_cumprod_t = sqrt_one_minus_alphas_cumprod_t.unsqueeze(-1)
        
        # x_0 = (x_t - sqrt(1 - alpha_cumprod_t) * noise) / sqrt(alpha_cumprod_t)
        pred_x_start = (x_t - sqrt_one_minus_alphas_cumprod_t * pred_noise) / sqrt_alphas_cumprod_t
        
        if clip_denoised:
            pred_x_start = torch.clamp(pred_x_start, -1.0, 1.0)
        
        # 计算后验均值和方差
        posterior_mean_coef1_t = self.posterior_mean_coef1[t]
        posterior_mean_coef2_t = self.posterior_mean_coef2[t]
        posterior_variance_t = self.posterior_variance[t]
        posterior_log_variance_t = self.posterior_log_variance_clipped[t]
        
        while len(posterior_mean_coef1_t.shape) < len(x_t.shape):
            posterior_mean_coef1_t = posterior_mean_coef1_t.unsqueeze(-1)
            posterior_mean_coef2_t = posterior_mean_coef2_t.unsqueeze(-1)
            posterior_variance_t = posterior_variance_t.unsqueeze(-1)
            posterior_log_variance_t = posterior_log_variance_t.unsqueeze(-1)
        
        mean = posterior_mean_coef1_t * pred_x_start + posterior_mean_coef2_t * x_t
        
        return mean, posterior_variance_t, posterior_log_variance_t
    
    def p_sample(self, model, x_t, t, y=None):
        """
        反向采样一步：从x_t采样x_{t-1}
        
        Args:
            model: 去噪模型
            x_t: 当前时刻的数据
            t: 当前时间步
            y: 条件标签（可选）
            
        Returns:
            x_{t-1}: 去噪一步后的数据
        """
        mean, variance, log_variance = self.p_mean_variance(model, x_t, t, y)
        
        noise = torch.randn_like(x_t)
        # 当t=0时不添加噪声
        nonzero_mask = (t != 0).float()
        while len(nonzero_mask.shape) < len(x_t.shape):
            nonzero_mask = nonzero_mask.unsqueeze(-1)
        
        # x_{t-1} = mean + sqrt(variance) * noise
        x_t_minus_1 = mean + nonzero_mask * torch.sqrt(variance) * noise
        
        return x_t_minus_1
    
    def p_sample_loop(self, model, shape, y=None, progress=True):
        """
        完整的反向采样过程：从纯噪声x_T采样到x_0
        
        Args:
            model: 去噪模型
            shape: 生成数据的shape [B, C, H, W]
            y: 条件标签（可选）
            progress: 是否显示进度
            
        Returns:
            x_0: 生成的数据
        """
        device = next(model.parameters()).device
        b = shape[0]
        
        # 从纯噪声开始
        x_t = torch.randn(shape).to(device)
        
        # 逐步去噪
        timesteps = list(range(self.num_timesteps))[::-1]
        
        for i, t_val in enumerate(timesteps):
            if progress and i % 100 == 0:
                print(f'采样进度: {i}/{len(timesteps)}')
            
            t = torch.full((b,), t_val, device=device, dtype=torch.long)
            x_t = self.p_sample(model, x_t, t, y)
        
        return x_t
    
    def training_loss(self, model, x_start, t, y=None):
        """
        计算训练loss：简化的ELBO（Evidence Lower Bound）
        
        在DDPM中，训练目标是预测添加的噪声：
        L = E_{t, x_0, epsilon} [||epsilon - epsilon_theta(x_t, t)||^2]
        
        Args:
            model: 去噪模型
            x_start: 原始数据 x_0
            t: 时间步
            y: 条件标签（可选）
            
        Returns:
            loss: MSE loss
        """
        # 采样噪声并生成x_t
        noise = torch.randn_like(x_start)
        x_t, _ = self.q_sample(x_start, t, noise)
        
        # 模型预测噪声
        pred_noise = model(x_t, t, y)
        
        # 计算MSE loss
        loss = nn.functional.mse_loss(pred_noise, noise)
        
        return loss


if __name__ == '__main__':
    # 测试DDPM
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    ddpm = DDPM(num_timesteps=1000, device=device)
    
    # 测试前向扩散
    x_0 = torch.randn(2, 1, 28, 28).to(device)
    t = torch.randint(0, 1000, (2,)).to(device)
    x_t, noise = ddpm.q_sample(x_0, t)
    
    print(f"x_0 shape: {x_0.shape}")
    print(f"x_t shape: {x_t.shape}")
    print(f"noise shape: {noise.shape}")
    print("DDPM 测试完成!")

