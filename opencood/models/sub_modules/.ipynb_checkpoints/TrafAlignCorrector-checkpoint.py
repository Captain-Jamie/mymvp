import torch
from torch import nn
import math
from torchvision.ops import DeformConv2d


# =================================================================================
# 第一部分: 辅助模块 (主校正模块所需)
# 注意: 这些是根据提供的 TrafAlign 代码的简化实现，以确保模块的自包含性。
# =================================================================================

class DoubleConv(nn.Module):
    """(卷积 => [BN] => ReLU) * 2"""

    def __init__(self, in_channels, out_channels, mid_channels=None):
        super().__init__()
        if not mid_channels:
            mid_channels = out_channels
        self.double_conv = nn.Sequential(
            nn.Conv2d(in_channels, mid_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(mid_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(mid_channels, out_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True)
        )

    def forward(self, x):
        return self.double_conv(x)


class Down(nn.Module):
    """最大池化下采样 + 双卷积"""

    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.maxpool_conv = nn.Sequential(
            nn.MaxPool2d(2),
            DoubleConv(in_channels, out_channels)
        )

    def forward(self, x):
        return self.maxpool_conv(x)


class Up(nn.Module):
    """转置卷积上采样 + 双卷积"""

    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.up = nn.ConvTranspose2d(in_channels, in_channels // 2, kernel_size=2, stride=2)
        self.conv = DoubleConv(in_channels, out_channels)

    def forward(self, x1, x2):
        x1 = self.up(x1)
        # 填充x1以匹配x2的尺寸
        diffY = x2.size()[2] - x1.size()[2]
        diffX = x2.size()[3] - x1.size()[3]
        x1 = nn.functional.pad(x1, [diffX // 2, diffX - diffX // 2,
                                    diffY // 2, diffY - diffY // 2])
        x = torch.cat([x2, x1], dim=1)
        return self.conv(x)


class FieldPredictor(nn.Module):
    """
    使用类U-Net架构从特征图中预测轨迹场。
    这是对TrafAlign论文逻辑的复现。
    """

    def __init__(self, in_channels: int, field_dim: int = 16):
        super().__init__()
        self.inc = DoubleConv(in_channels, 16)
        self.down1 = Down(16, 32)
        self.down2 = Down(32, 64)
        self.up1 = Up(64, 32)
        self.up2 = Up(32, 16)
        self.outc = nn.Conv2d(16, field_dim, kernel_size=1)
        self.norm = nn.Sigmoid()

    def forward(self, x):
        x1 = self.inc(x)
        x2 = self.down1(x1)
        x3 = self.down2(x2)
        x = self.up1(x3, x2)
        x = self.up2(x, x1)
        x = self.outc(x)
        x_traj = self.norm(x)
        return x_traj


class OffsetGenerator(nn.Module):
    """
    从轨迹场为可变形卷积层生成偏移量。
    这是对TrafAlign论文逻辑的复现。
    """

    def __init__(self, in_channels: int, out_channels: int, kernel_size: int = 3):
        super().__init__()
        self.offset_layer = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size=kernel_size, padding=kernel_size // 2),
            nn.BatchNorm2d(out_channels),
            nn.PReLU(),
            nn.Conv2d(out_channels, out_channels, kernel_size=kernel_size, padding=kernel_size // 2),
            nn.BatchNorm2d(out_channels),
            nn.PReLU()
        )
        self._init_weights()

    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')

    def forward(self, x_traj):
        return self.offset_layer(x_traj)


# =================================================================================
# 第二部分: 主校正模块 (修正版)
# =================================================================================

class TrafAlignCorrector(nn.Module):
    """
    一个独立的特征校正模块，封装了TrafAlign的核心思想。
    它接收一个历史特征序列，对其进行聚合，嵌入时延信息，
    然后预测一个运动场，通过可变形卷积来校正最新的特征。
    """

    def __init__(self, feature_channels: int, time_emb_dim: int = 256, field_dim: int = 3, kernel_size: int = 3):
        """
        初始化TrafAlignCorrector模块。

        参数:
            feature_channels (int): 输入特征图的通道数。
            time_emb_dim (int): 正弦时间编码的维度。
            field_dim (int): 中间轨迹场的维度。
            kernel_size (int): 最终可变形卷积的核大小。
        """
        super().__init__()
        self.feature_channels = feature_channels
        self.time_emb_dim = time_emb_dim
        self.kernel_size = kernel_size

        # 用于融合特征与时间编码的层 (论文中的 tfn_layer)
        self.tfn_layer = nn.Sequential(
            nn.Conv2d(feature_channels + time_emb_dim, feature_channels, kernel_size=1),
            nn.BatchNorm2d(feature_channels),
            nn.ReLU(inplace=True),
        )

        # 轨迹场预测器 (U-Net)
        self.field_predictor = FieldPredictor(in_channels=feature_channels, field_dim=field_dim)

        # 偏移量和掩码生成器
        # 偏移量的输出通道数 = 2 * K * K (每个卷积核点的dx, dy)
        # 掩码的输出通道数 = K * K (每个卷积核点的一个权重)
        offset_channels = 2 * kernel_size * kernel_size
        mask_channels = kernel_size * kernel_size
        self.offset_generator = OffsetGenerator(in_channels=field_dim, out_channels=offset_channels + mask_channels)

        # 可变形修正卷积
        self.correction_conv = DeformConv2d(
            in_channels=feature_channels,
            out_channels=feature_channels,
            kernel_size=kernel_size,
            padding=(kernel_size - 1) // 2,
            bias=False
        )

    def _get_sinusoidal_time_embedding(self, delays: torch.Tensor) -> torch.Tensor:
        """为延迟值创建正弦时间编码。"""
        if self.time_emb_dim % 2 != 0:
            raise ValueError(f"时间编码维度 time_emb_dim 必须是偶数, 但传入了 {self.time_emb_dim}")

        # 准备计算
        delays = delays.unsqueeze(-1)  # 形状: (B, 1)
        half_dim = self.time_emb_dim // 2

        # 计算除法项
        div_term = torch.exp(
            torch.arange(half_dim, device=delays.device) * -(math.log(10000.0) / half_dim))  # 形状: (E/2)

        # 计算正弦和余弦编码
        embeddings = delays * div_term  # 形状: (B, E/2)
        sin_emb = torch.sin(embeddings)
        cos_emb = torch.cos(embeddings)

        # 将正弦和余弦编码交错拼接
        time_emb = torch.cat([sin_emb, cos_emb], dim=-1)  # 形状: (B, E)

        # 调整形状为 (B, E, 1, 1) 以便与特征图拼接
        return time_emb.unsqueeze(-1).unsqueeze(-1)

    def forward(self, feature_sequence: torch.Tensor, delays: torch.Tensor) -> torch.Tensor:
        """
        校正器的前向传播函数。

        参数:
            feature_sequence (torch.Tensor): 输入的历史特征序列，
                                             形状为 (B, K, C, H, W)。
            delays (torch.Tensor): 一个包含批次中每个样本延迟值的张量，
                                   形状为 (B,)。

        返回:
            torch.Tensor: 校正后的特征图，形状为 (B, C, H, W)。
        """
        B, K, C, H, W = feature_sequence.shape

        # ======================= 【核心修改】 =======================
        # 步骤1: 聚合历史特征以获得一个具备运动信息的表示。
        # 这等同于原论文代码中的 sum(0) 操作。
        aggregated_feature = torch.sum(feature_sequence, dim=1)  # 形状: (B, C, H, W)

        # 步骤2: 生成时间编码并与聚合后的特征融合。
        # 这一步告诉网络需要根据学习到的运动信息补偿多少。
        time_embedding = self._get_sinusoidal_time_embedding(delays)  # 形状: (B, E, 1, 1)
        time_embedding = time_embedding.expand(-1, -1, H, W)  # 形状: (B, E, H, W)

        features_with_time = torch.cat([aggregated_feature, time_embedding], dim=1)  # 形状: (B, C+E, H, W)
        fused_features = self.tfn_layer(features_with_time)  # 形状: (B, C, H, W)

        # 步骤3: 从融合后的、包含运动信息的特征中预测轨迹场。
        trajectory_field = self.field_predictor(fused_features)  # 形状: (B, field_dim, H, W)

        # 步骤4: 生成偏移量和掩码。
        offset_and_mask = self.offset_generator(trajectory_field)  # 形状: (B, 3*K*K, H, W)

        k2 = self.kernel_size * self.kernel_size
        offset = offset_and_mask[:, :2 * k2, :, :]  # 形状: (B, 2*K*K, H, W)
        mask = torch.sigmoid(offset_and_mask[:, 2 * k2:, :, :])  # 形状: (B, K*K, H, W)

        # 步骤5: 应用可变形卷积来校正最新的特征图。
        # 我们使用全部历史信息来预测运动，但只将校正应用于实际有时延的那一帧特征。
        feature_to_correct = feature_sequence[:, -1]
        corrected_feature = self.correction_conv(feature_to_correct, offset, mask)
        # ======================================================================

        return corrected_feature