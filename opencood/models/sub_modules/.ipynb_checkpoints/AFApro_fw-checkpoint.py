import math

import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision.ops import DeformConv2d
from typing import List

from opencood.models.sub_modules.SwinTransformer import SwinTransformerRefiner


# =============================================================================
# 第一部分：模型定义 (已修正)
# =============================================================================

class FiLMLikeNorm2d(nn.Module):
    """
    频道归一化 + 可选 FiLM（这里保留接口，若外部已FiLM可置空传参）。
    """
    def __init__(self, num_channels: int, eps: float = 1e-5, affine: bool = True):
        super().__init__()
        # 用 GroupNorm(1, C) 近似 LayerNorm over channels on 2D maps
        self.norm = nn.GroupNorm(1, num_channels, eps=eps, affine=affine)

    def forward(self, x: torch.Tensor, gamma: torch.Tensor = None, beta: torch.Tensor = None):
        # x: [B, C, H, W], gamma/beta: [B, C, 1, 1]
        x = self.norm(x)
        if gamma is not None and beta is not None:
            x = x * gamma + beta
        return x


class CTSSMBlock(nn.Module):
    """
    单个 CT-SSM 时序块：
    - 连续时间衰减 exp(-softplus(lambda) * t)
    - 选择性门控
    - 残差投影和通道混合
    """
    def __init__(self, channels: int, use_film: bool = True):
        super().__init__()
        self.C = channels
        # 状态演化与读出参数（逐通道可学习）
        self.lambda_raw = nn.Parameter(torch.zeros(channels))  # -> softplus -> lambda >= 0
        self.B = nn.Parameter(torch.randn(channels) * 0.02)
        self.Cr = nn.Parameter(torch.randn(channels) * 0.02)
        self.D = nn.Parameter(torch.ones(channels))  # 残差直通

        # 输入与门控的1x1投影
        self.in_proj = nn.Conv2d(channels, channels, kernel_size=1)
        self.gate_proj = nn.Conv2d(channels, channels, kernel_size=1)

        # 归一化与通道混合
        self.norm = FiLMLikeNorm2d(channels)
        self.mix = nn.Sequential(
            nn.Conv2d(channels, channels * 2, kernel_size=1),
            nn.GLU(dim=1),  # SwiGLU近似：通道门控混合
            nn.Conv2d(channels, channels, kernel_size=1)
        )

    def forward(self,
                x_seq: torch.Tensor,   # [B, K, C, H, W]
                delays: torch.Tensor,  # [B] (秒)，对每个样本的统一时延（可根据需要改成[K]逐帧）
                gamma: torch.Tensor = None,  # [B, C, 1, 1]（可选）
                beta: torch.Tensor = None    # [B, C, 1, 1]（可选）
                ) -> torch.Tensor:
        B, K, C, H, W = x_seq.shape
        assert C == self.C

        # 预投影与门控
        x_flat = x_seq.view(B * K, C, H, W)
        x_proj = self.in_proj(x_flat)
        g_proj = self.gate_proj(x_flat)
        g = torch.sigmoid(g_proj)  # [B*K, C, H, W]
        xg = x_proj * g
        xg = xg.view(B, K, C, H, W)

        # 连续时间衰减系数：alpha = exp(-softplus(lambda) * t)
        lam = F.softplus(self.lambda_raw)  # [C]
        # delays: [B] -> [B, 1, 1, 1] for broadcast
        t = delays.view(B, 1, 1, 1)
        # alpha per (B, C): allow batch-specific decay
        # shape to [B, C, 1, 1]
        alpha = torch.exp(-lam.view(1, C, 1, 1) * t)  # [B, C, 1, 1]
        Bv = self.B.view(1, C, 1, 1)
        Cr = self.Cr.view(1, C, 1, 1)
        Dv = self.D.view(1, C, 1, 1)

        # 扫描（单向），维护逐像素状态
        s = torch.zeros(B, C, H, W, device=x_seq.device, dtype=x_seq.dtype)
        y_acc = None
        for i in range(K):
            xi = xg[:, i]  # [B, C, H, W]
            s = alpha * s + Bv * xi
            yi = Cr * s + Dv * xi
            # 保留最后一步的聚合（或平均/加权汇聚也可）
            y_acc = yi if y_acc is None else (y_acc + yi)

        # 归一化 + FiLM + 通道混合 + 残差
        y = y_acc / K
        y = self.norm(y, gamma, beta)
        y = y + self.mix(y)
        return y  # [B, C, H, W]


class CTSSMAggregator(nn.Module):
    """
    两层 CT-SSM 堆叠的时序聚合器（替换 ConvGRU）。
    - 输入:  [B, K, C, H, W]
    - 输出:  [B, C, H, W]
    - 支持可选 FiLM（若外部已做FiLM，可传 None）
    """
    def __init__(self, channels: int, num_blocks: int = 2, use_film: bool = True):
        super().__init__()
        self.blocks = nn.ModuleList([CTSSMBlock(channels, use_film=use_film) for _ in range(num_blocks)])

    def forward(self,
                x_seq: torch.Tensor,         # [B, K, C, H, W]（通常是encoder后的特征序列）
                delays: torch.Tensor,        # [B]
                gamma: torch.Tensor = None,  # [B, C, 1, 1]（可选）
                beta: torch.Tensor = None    # [B, C, 1, 1]（可选）
                ) -> torch.Tensor:
        y = x_seq
        out = None
        # 堆叠多个时序块，块与块之间复用同一 delays（可根据需要加入dropout/残差）
        for blk in self.blocks:
            out = blk(y, delays, gamma, beta)
            # 将块输出作为下一块的恒定序列（broadcast成长度K=1的退火，再与原序列融合更稳）
            # 这里采用“残差回灌”策略：把块输出拼回序列末端，增强后续块的时序记忆
            y = torch.cat([y[:, :-1], out.unsqueeze(1)], dim=1)
        return out  # [B, C, H, W]


class LearnableFourierFeatures(nn.Module):
    """
    可学习的傅里叶特征嵌入模块
    """

    def __init__(self, embed_dim: int, sigma: float = 1.0):
        super().__init__()
        # embed_dim 必须是偶数
        if embed_dim % 2 != 0:
            raise ValueError(f"embed_dim 必须是偶数, 但收到了 {embed_dim}")

        half_dim = embed_dim // 2
        # W 和 B 矩阵随机初始化，并设为可学习参数
        # sigma 控制了初始化频率的范围，是一个重要的超参数
        self.W = nn.Parameter(torch.randn(1, half_dim) * sigma, requires_grad=True)
        self.B = nn.Parameter(torch.randn(1, half_dim) * 2 * torch.pi, requires_grad=True)

    def forward(self, t: torch.Tensor) -> torch.Tensor:
        # t 的 shape: [B, 1]
        t_proj = 2 * torch.pi * t @ self.W + self.B
        return torch.cat([torch.sin(t_proj), torch.cos(t_proj)], dim=-1)


class TimeEncoderFiLM(nn.Module):
    """
    时间编码器, 使用LFF生成FiLM层的 gamma 和 beta 参数
    """

    def __init__(self, time_embed_dim: int, feature_channels: int):
        super().__init__()
        self.lff = LearnableFourierFeatures(embed_dim=time_embed_dim)

        # 一个MLP，将LFF嵌入向量映射为 gamma 和 beta
        # 我们需要为 feature_channels 的每个通道生成一个 gamma 和一个 beta
        self.mlp = nn.Sequential(
            nn.Linear(time_embed_dim, feature_channels),
            nn.ReLU(),
            nn.Linear(feature_channels, 2 * feature_channels)  # 输出维度是特征通道数的两倍
        )

    def forward(self, delays: torch.Tensor) -> (torch.Tensor, torch.Tensor):
        # delays shape: [B]
        # 1. 增加一个维度以进行LFF计算
        t = delays.unsqueeze(-1)  # Shape: [B, 1]

        # 2. 通过LFF和MLP生成调制参数
        embedding = self.lff(t)  # Shape: [B, time_embed_dim]
        modulation = self.mlp(embedding)  # Shape: [B, 2 * feature_channels]

        # 3. 将输出分割为 gamma 和 beta
        gamma, beta = modulation.chunk(2, dim=-1)  # Each shape: [B, feature_channels]

        # 4. 增加H和W维度，以便广播到整个特征图
        # 最终 shape: [B, feature_channels, 1, 1]
        return gamma.unsqueeze(-1).unsqueeze(-1), beta.unsqueeze(-1).unsqueeze(-1)


class FlowFieldPredictor(nn.Module):
    """混合式运动预测器，架构为：Encoder -> ConvGRU -> Transformer -> Decoder"""

    def __init__(self, input_channels: int,
                 hidden_channels: int = 64,
                 transformer_layers: int = 2,
                 nhead: int = 4,
                 swin_input_resolution: tuple = (12, 44),
                 swin_window_size: int = 4,
                 time_embed_dim: int = 64):
        super().__init__()
        # 实例化新的时间编码器
        self.time_encoder = TimeEncoderFiLM(time_embed_dim, input_channels)
        # (a) 编码器 (这里使用我们上一轮修改后的版本)
        self.encoder = nn.Sequential(
            nn.Conv2d(input_channels, hidden_channels // 2, kernel_size=3, stride=2, padding=1),
            nn.BatchNorm2d(hidden_channels // 2), nn.ReLU(inplace=True),
            nn.Conv2d(hidden_channels // 2, hidden_channels, kernel_size=3, stride=2, padding=1),
            nn.BatchNorm2d(hidden_channels), nn.ReLU(inplace=True),
            nn.Conv2d(hidden_channels, hidden_channels, kernel_size=3, stride=2, padding=1),
            nn.BatchNorm2d(hidden_channels), nn.ReLU(inplace=True)
        )
        # (b) CT_SSM 时序聚合器
        self.temporal_aggregator = CTSSMAggregator(hidden_channels, num_blocks=2, use_film=True)
        # FiLM 通道投影层
        self.film_proj = nn.Conv2d(input_channels, hidden_channels, kernel_size=1)


        # (c) 实例化新的 Swin Transformer 精炼器
        self.spatial_refiner = SwinTransformerRefiner(
            in_chans=hidden_channels,
            input_resolution=swin_input_resolution,
            window_size=swin_window_size,
            depth=transformer_layers,
            num_heads=nhead
        )

        # (d) 解码器
        self.decoder = nn.Sequential(
            nn.ConvTranspose2d(hidden_channels, hidden_channels, kernel_size=3, stride=2, padding=1, output_padding=1),
            nn.BatchNorm2d(hidden_channels), nn.ReLU(inplace=True),
            nn.ConvTranspose2d(hidden_channels, hidden_channels // 2, kernel_size=3, stride=2, padding=1,
                               output_padding=1), nn.BatchNorm2d(hidden_channels // 2), nn.ReLU(inplace=True),
            nn.ConvTranspose2d(hidden_channels // 2, hidden_channels // 2, kernel_size=3, stride=2, padding=1,
                               output_padding=1), nn.BatchNorm2d(hidden_channels // 2), nn.ReLU(inplace=True)
        )

        # 目标是为每个像素预测一个 (dx, dy) 运动矢量，因此输出通道数为 2。
        self.output_head = nn.Conv2d(hidden_channels // 2, 2, kernel_size=3, padding=1)


    def forward(self, feature_sequence: torch.Tensor, delays: torch.Tensor) -> torch.Tensor:
        B, K, C, H, W = feature_sequence.shape

        # 调用时间编码器，一次性生成 gamma 和 beta
        gamma, beta = self.time_encoder(delays)
        # gamma 和 beta 的 shape 都是 [B, C, 1, 1]

        # 2) 编码并逐帧 FiLM
        encoded_frames = []
        for i in range(K):
            current_frame = feature_sequence[:, i]      # [B, C_in, H, W]
            # FiLM: 让时间信息动态地调制每一帧的空间特征
            modulated = current_frame * gamma + beta    # [B, C_in, H, W]
            encoded = self.encoder(modulated)           # [B, C_hid, h_enc, w_enc]
            encoded_frames.append(encoded)
        x_seq = torch.stack(encoded_frames, dim=1)      # [B, K, C_hid, h_enc, w_enc]

        # 3) CT-SSM 时序聚合
        # 注意：这里也把 FiLM 传入，让延时信息继续影响聚合（可选）
        # 通过通道投影层确保 gamma/beta 维度匹配
        gamma_hid = self.film_proj(gamma)  # [B, C_hid, 1, 1]
        beta_hid = self.film_proj(beta)  # [B, C_hid, 1, 1]

        h_cur = self.temporal_aggregator(x_seq, delays, gamma=gamma_hid, beta=beta_hid)  # or pass gamma/beta after channel match

        # 使用 Swin Transformer 进一步精炼时序聚合后的特征
        refined_hidden = self.spatial_refiner(h_cur)

        # 假设 decoded_feature 的 shape 是 [B, C_out, H, W]
        decoded_feature = self.decoder(refined_hidden)

        # 【核心修改点】: 通过 output_head 得到光流场
        # flow_field 的 shape: [B, 2, H, W]
        # flow_field[:, 0, :, :] 代表 dx (水平方向位移)
        # flow_field[:, 1, :, :] 代表 dy (垂直方向位移)
        # 注意：这里的单位是“像素”。
        flow_field = self.output_head(decoded_feature)

        return flow_field


class FeatureWarper(nn.Module):
    """顶层模块，执行完整的“主干校正 + 历史残差修正”流程。"""

    def __init__(self, feature_channels: int, num_history_frames: int):
        super().__init__()
        self.num_history_frames = num_history_frames

        # 实例化新的光流预测器
        self.motion_predictor = FlowFieldPredictor(input_channels=feature_channels)

    def forward(self, feature_sequence: torch.Tensor,
                delays: torch.Tensor) -> torch.Tensor:
        assert feature_sequence.size(1) == self.num_history_frames, "输入序列长度K与模块初始化不符"
        
        # print("FeatureWarperFeatureWarperFeatureWarperFeatureWarper")

        # 1. 调用预测器，获取光流场
        # flow_field shape: [B, 2, H, W], 单位: 像素
        flow_field = self.motion_predictor(feature_sequence, delays)

        # 2. 获取需要被校正的、延迟的特征（即序列中最新的特征）
        f_delayed = feature_sequence[:, -1]
        B, C, H, W = f_delayed.shape

        # 3. 创建一个标准化的采样网格 (Grid)
        # grid_sample 需要的坐标范围是 [-1, 1]
        y_coords, x_coords = torch.meshgrid(torch.linspace(-1, 1, H, device=f_delayed.device),
                                            torch.linspace(-1, 1, W, device=f_delayed.device),
                                            indexing='ij')
        # grid shape: [H, W, 2], 最后一维是 (x, y) 坐标
        base_grid = torch.stack((x_coords, y_coords), 2)
        # base_grid shape: [1, H, W, 2], 扩展batch维度
        base_grid = base_grid.unsqueeze(0).expand(B, -1, -1, -1)

        # 4. 根据光流场调整 (offset) 网格
        # 需要将像素单位的光流场，转换为 [-1, 1] 范围内的偏移量
        # flow_field shape: [B, 2, H, W] -> [B, H, W, 2]
        offset_grid = flow_field.permute(0, 2, 3, 1)

        # 归一化: 2/W 和 2/H 是因为 [-1, 1] 的总范围是 2
        scaling_factor = torch.tensor([2.0 / W, 2.0 / H], device=f_delayed.device)
        offset_grid = offset_grid * scaling_factor

        # 最终的采样网格 = 基础网格 + 偏移量
        # 这里是反向扭曲，所以是 base_grid + offset，而不是减
        sampling_grid = base_grid + offset_grid

        # 5. 执行可微分的网格采样 (Warping)
        f_aligned = F.grid_sample(
            input=f_delayed,
            grid=sampling_grid,
            mode='bilinear',  # 双线性插值
            padding_mode='border',  # 边界填充模式
            align_corners=False  # 推荐设置为 False
        )

        return f_aligned


# =============================================================================
# 第二部分：测试函数
# =============================================================================
# ... existing code ...
def test_corrector():
    """一个简单的测试函数，用于验证AsynchronousFeatureCorrector模块是否能正常工作。"""
    print("--- 开始测试 AsynchronousFeatureCorrector ---")

    # 1. 定义超参数
    B = 2
    D = 384
    H = 96
    W = 352
    K = 3

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"使用的设备: {device}")

    # 2. 实例化模型
    model = FeatureWarper(feature_channels=D, num_history_frames=K).to(device)
    model.eval()

    # 3. 模拟输入数据
    print(f"\n正在生成模拟输入数据...")
    dummy_sequence = torch.randn(B, K, D, H, W).to(device)
    print(f"输入特征序列 'feature_sequence' 形状: {dummy_sequence.shape}")

    # 【修改点】生成与输入序列匹配的 delays 张量
    # 假设每个样本的时延都是随机的，形状为 (B,)
    dummy_delays = torch.rand(B).to(device) * 0.5  # 时延在 0-0.5 秒之间
    print(f"输入时延 'delays' 形状: {dummy_delays.shape}")

    # 4. 执行前向传播
    print("\n执行前向传播...")
    with torch.no_grad():
        # 【修改点】将 delays 作为参数传入
        output_feature = model(dummy_sequence, dummy_delays)
    print("前向传播完成！")

    # 5. 验证输出
    print(f"\n输出特征 'output_feature' 形状: {output_feature.shape}")

    expected_shape = (B, D, H, W)
    assert output_feature.shape == expected_shape, f"输出形状错误！期望得到 {expected_shape}, 实际得到 {output_feature.shape}"

    print("\n输出形状正确！模块按预期输出了一个单帧的、补偿后的特征图。")
    print("--- 测试成功！ ---")


if __name__ == '__main__':
    test_corrector()
