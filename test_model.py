"""
快速测试DiT模型的各个组件是否正常工作
"""
import torch
from model import DiT, PatchEmbed, DiTBlock, TimestepEmbedder, LabelEmbedder
from ddpm import DDPM
from rectified_flow import RectifiedFlow


def test_patch_embed():
    print("=" * 80)
    print("测试 PatchEmbed...")
    print("=" * 80)
    
    patch_embed = PatchEmbed(img_size=28, patch_size=4, in_channels=1, embed_dim=256)
    x = torch.randn(2, 1, 28, 28)
    out = patch_embed(x)
    
    print(f"输入shape: {x.shape}")
    print(f"输出shape: {out.shape}")
    print(f"预期shape: (2, 49, 256)  # 49 = (28/4)^2")
    assert out.shape == (2, 49, 256), f"PatchEmbed输出shape错误: {out.shape}"
    print("✓ PatchEmbed 测试通过!\n")


def test_timestep_embedder():
    print("=" * 80)
    print("测试 TimestepEmbedder...")
    print("=" * 80)
    
    t_embedder = TimestepEmbedder(hidden_size=256)
    t = torch.randint(0, 1000, (2,)).float()
    t_emb = t_embedder(t)
    
    print(f"输入时间步: {t}")
    print(f"输出shape: {t_emb.shape}")
    print(f"预期shape: (2, 256)")
    assert t_emb.shape == (2, 256), f"TimestepEmbedder输出shape错误: {t_emb.shape}"
    print("✓ TimestepEmbedder 测试通过!\n")


def test_label_embedder():
    print("=" * 80)
    print("测试 LabelEmbedder...")
    print("=" * 80)
    
    y_embedder = LabelEmbedder(num_classes=10, hidden_size=256, dropout_prob=0.1)
    y = torch.tensor([0, 5])
    y_emb = y_embedder(y, train=True)
    
    print(f"输入标签: {y}")
    print(f"输出shape: {y_emb.shape}")
    print(f"预期shape: (2, 256)")
    assert y_emb.shape == (2, 256), f"LabelEmbedder输出shape错误: {y_emb.shape}"
    print("✓ LabelEmbedder 测试通过!\n")


def test_dit_block():
    print("=" * 80)
    print("测试 DiTBlock...")
    print("=" * 80)
    
    block = DiTBlock(hidden_size=256, num_heads=8)
    x = torch.randn(2, 49, 256)  # [B, N, D]
    c = torch.randn(2, 256)       # [B, D]
    out = block(x, c)
    
    print(f"输入shape: x={x.shape}, c={c.shape}")
    print(f"输出shape: {out.shape}")
    print(f"预期shape: (2, 49, 256)")
    assert out.shape == x.shape, f"DiTBlock输出shape错误: {out.shape}"
    print("✓ DiTBlock 测试通过!\n")


def test_dit_model():
    print("=" * 80)
    print("测试完整 DiT 模型...")
    print("=" * 80)
    
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print(f"使用设备: {device}")
    
    model = DiT(
        img_size=28,
        patch_size=4,
        in_channels=1,
        hidden_size=256,
        depth=6,
        num_heads=8,
        num_classes=10,
        learn_sigma=False
    ).to(device)
    
    # 计算参数量
    total_params = sum(p.numel() for p in model.parameters())
    print(f"模型总参数量: {total_params:,}")
    
    # 测试前向传播
    x = torch.randn(2, 1, 28, 28).to(device)
    t = torch.randint(0, 1000, (2,)).float().to(device)
    y = torch.tensor([1, 5]).to(device)
    
    out = model(x, t, y)
    
    print(f"输入shape: x={x.shape}, t={t.shape}, y={y.shape}")
    print(f"输出shape: {out.shape}")
    expected_channels = 2 if model.learn_sigma else 1
    print(f"预期shape: (2, {expected_channels}, 28, 28)")
    assert out.shape == (2, expected_channels, 28, 28), f"DiT输出shape错误: {out.shape}"
    print("✓ DiT模型 测试通过!\n")


def test_rectified_flow():
    print("=" * 80)
    print("测试 Rectified Flow...")
    print("=" * 80)
    
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    rf = RectifiedFlow()
    
    x_1 = torch.randn(2, 1, 28, 28).to(device)
    t = torch.rand(2).to(device)
    
    x_t, x_0 = rf.create_flow(x_1, t)
    
    print(f"x_1 shape: {x_1.shape}")
    print(f"x_t shape: {x_t.shape}")
    print(f"x_0 shape: {x_0.shape}")
    assert x_t.shape == x_1.shape, f"RF输出shape错误"
    assert x_0.shape == x_1.shape, f"RF输出shape错误"
    print("✓ Rectified Flow 测试通过!\n")


def test_ddpm():
    print("=" * 80)
    print("测试 DDPM...")
    print("=" * 80)
    
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    ddpm = DDPM(num_timesteps=1000, device=device)
    
    x_0 = torch.randn(2, 1, 28, 28).to(device)
    t = torch.randint(0, 1000, (2,)).to(device)
    
    x_t, noise = ddpm.q_sample(x_0, t)
    
    print(f"x_0 shape: {x_0.shape}")
    print(f"x_t shape: {x_t.shape}")
    print(f"noise shape: {noise.shape}")
    assert x_t.shape == x_0.shape, f"DDPM输出shape错误"
    assert noise.shape == x_0.shape, f"DDPM输出shape错误"
    print("✓ DDPM 测试通过!\n")


def test_training_compatibility():
    """测试模型与训练流程的兼容性"""
    print("=" * 80)
    print("测试训练兼容性...")
    print("=" * 80)
    
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    
    # 创建模型
    model = DiT(
        img_size=28,
        patch_size=4,
        hidden_size=128,  # 使用小模型加快测试
        depth=2,
        num_heads=4,
        num_classes=10,
        learn_sigma=False
    ).to(device)
    
    # 测试 Rectified Flow 训练
    print("测试 RF 训练流程...")
    rf = RectifiedFlow()
    x_1 = torch.randn(4, 1, 28, 28).to(device)
    y = torch.tensor([0, 1, 2, 3]).to(device)
    t = torch.rand(4).to(device)
    
    x_t, x_0 = rf.create_flow(x_1, t)
    v_pred = model(x_t, t, y)
    loss = rf.mse_loss(v_pred, x_1, x_0)
    
    print(f"RF Loss: {loss.item():.6f}")
    assert loss.item() > 0, "RF loss应该为正值"
    print("✓ RF训练兼容性测试通过!")
    
    # 测试 DDPM 训练
    print("\n测试 DDPM 训练流程...")
    model_ddpm = DiT(
        img_size=28,
        patch_size=4,
        hidden_size=128,
        depth=2,
        num_heads=4,
        num_classes=10,
        learn_sigma=True  # DDPM学习方差
    ).to(device)
    
    ddpm = DDPM(num_timesteps=1000, device=device)
    x_0 = torch.randn(4, 1, 28, 28).to(device)
    t = torch.randint(0, 1000, (4,)).to(device)
    y = torch.tensor([0, 1, 2, 3]).to(device)
    
    loss = ddpm.training_loss(model_ddpm, x_0, t, y)
    
    print(f"DDPM Loss: {loss.item():.6f}")
    assert loss.item() > 0, "DDPM loss应该为正值"
    print("✓ DDPM训练兼容性测试通过!\n")


if __name__ == '__main__':
    print("\n")
    print("*" * 80)
    print("开始测试 DiT 模型及相关组件...")
    print("*" * 80)
    print("\n")
    
    try:
        # 测试各个组件
        test_patch_embed()
        test_timestep_embedder()
        test_label_embedder()
        test_dit_block()
        test_dit_model()
        test_rectified_flow()
        test_ddpm()
        test_training_compatibility()
    
        
    except Exception as e:
        print("*" * 80)
        print(f"❌ 测试失败: {e}")
        print("*" * 80)
        import traceback
        traceback.print_exc()

