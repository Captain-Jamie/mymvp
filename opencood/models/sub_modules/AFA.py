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

class ConvGRUCell(nn.Module):
    """一个基础的卷积GRU单元。"""

    def __init__(self, input_dim: int, hidden_dim: int, kernel_size: int):
        super(ConvGRUCell, self).__init__()
        self.hidden_dim = hidden_dim
        padding = kernel_size // 2
        self.conv_gates = nn.Conv2d(input_dim + hidden_dim, 2 * hidden_dim, kernel_size, padding=padding)
        self.conv_can = nn.Conv2d(input_dim + hidden_dim, hidden_dim, kernel_size, padding=padding)

    def forward(self, input_tensor: torch.Tensor, h_cur: torch.Tensor) -> torch.Tensor:
        combined = torch.cat([input_tensor, h_cur], dim=1)
        gates = self.conv_gates(combined)
        reset_gate, update_gate = torch.sigmoid(gates).chunk(2, 1)
        combined_can = torch.cat([input_tensor, reset_gate * h_cur], dim=1)
        candidate = torch.tanh(self.conv_can(combined_can))
        h_next = (1 - update_gate) * h_cur + update_gate * candidate
        return h_next


class PositionalEncoding2D(nn.Module):
    """
    一个模块，用于生成固定的2D正弦/余弦位置编码。
    编码的生成方式是将d_model个通道分成两半，
    前半部分编码Y轴位置，后半部分编码X轴位置。
    """

    def __init__(self, d_model: int, max_h: int = 100, max_w: int = 100):
        """
        参数:
            d_model (int): 模型的通道数 (必须是偶数).
            max_h (int): 预计算位置编码的最大高度.
            max_w (int): 预计算位置编码的最大宽度.
        """
        super().__init__()
        if d_model % 2 != 0:
            raise ValueError(f"d_model 必须是偶数，但收到了 {d_model}")

        self.d_model = d_model

        # 创建一个足够大的位置编码矩阵
        pe = torch.zeros(d_model, max_h, max_w)

        # 计算 div_term
        half_d_model = d_model // 2
        div_term = torch.exp(torch.arange(0., half_d_model, 2) * -(math.log(10000.0) / half_d_model))

        # 计算Y轴的位置编码 (用于前一半通道)
        pos_y = torch.arange(max_h).unsqueeze(1)
        pe[0:half_d_model:2, :, :] = torch.sin(pos_y * div_term).permute(1, 0).unsqueeze(2)
        pe[1:half_d_model:2, :, :] = torch.cos(pos_y * div_term).permute(1, 0).unsqueeze(2)

        # 计算X轴的位置编码 (用于后一半通道)
        pos_x = torch.arange(max_w).unsqueeze(1)
        pe[half_d_model::2, :, :] = torch.sin(pos_x * div_term).permute(1, 0).unsqueeze(1)
        pe[half_d_model + 1::2, :, :] = torch.cos(pos_x * div_term).permute(1, 0).unsqueeze(1)

        # 将pe注册为模型的buffer。buffer是模型状态的一部分，但不是参数。
        # 它会被保存到state_dict中，但不会被优化器更新。
        # unsqueeze(0) 是为了方便后续广播 (batch dimension)
        self.register_buffer('pe', pe.unsqueeze(0))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        前向传播函数
        参数:
            x (torch.Tensor): 输入的特征图，形状为 (B, C, H, W)
        返回:
            torch.Tensor: 截取到输入尺寸的位置编码，形状为 (1, C, H, W)
        """
        # 从预计算的pe中截取与输入x相同H和W的部分
        return self.pe[:, :, :x.size(2), :x.size(3)]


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


class HybridMotionPredictor(nn.Module):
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
        # (b) ConvGRU 时序聚合核心
        self.conv_gru_cell = ConvGRUCell(hidden_channels, hidden_channels, kernel_size=3)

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
        # 重新定义 output_head
        # 它的任务是为 deformable convolution 的每个采样点(kernel_size*kernel_size) 预测 (dx, dy) 偏移量
        # 我们使用一个 3x3 的 kernel, 所以需要 3*3*2 = 18 个通道
        # 我们也让这个卷积层来预测 deformable conv 的 mask (可选但推荐)，增加 3*3 = 9 个通道
        # 总共需要 18 + 9 = 27 个通道
        self.kernel_size = 3
        self.output_head = nn.Conv2d(hidden_channels // 2,
                                     2 * self.kernel_size * self.kernel_size + self.kernel_size * self.kernel_size,
                                     kernel_size=3,
                                     padding=1)

    def forward(self, feature_sequence: torch.Tensor, delays: torch.Tensor) -> torch.Tensor:
        B, K, C, H, W = feature_sequence.shape

        # 调用时间编码器，一次性生成 gamma 和 beta
        gamma, beta = self.time_encoder(delays)
        # gamma 和 beta 的 shape 都是 [B, C, 1, 1]

        encoded_features = []
        for i in range(K):
            current_frame = feature_sequence[:, i]

            # FiLM: 让时间信息动态地调制每一帧的空间特征
            modulated_frame = current_frame * gamma + beta

            encoded_features.append(self.encoder(modulated_frame))

        h_enc, w_enc = encoded_features[0].shape[-2:]
        h_cur = torch.zeros(B, self.conv_gru_cell.hidden_dim, h_enc, w_enc, device=feature_sequence.device)
        for f_enc in encoded_features:
            h_cur = self.conv_gru_cell(f_enc, h_cur)

        # 使用 Swin Transformer 进一步精炼时序聚合后的特征
        refined_hidden = self.spatial_refiner(h_cur)
        # 返回的是 offset 和 mask 的拼接张量，而不是运动场
        decoded_feature = self.decoder(refined_hidden)
        offset_and_mask = self.output_head(decoded_feature)
        return offset_and_mask


class AsynchronousFeatureCorrector(nn.Module):
    """顶层模块，执行完整的“主干校正 + 历史残差修正”流程。"""

    def __init__(self, feature_channels: int, num_history_frames: int):
        super().__init__()
        self.num_history_frames = num_history_frames

        # 【修改点 3】: 初始化 motion_predictor
        # 注意它的输入通道数是 feature_channels, 因为我们在内部会拼接时延通道
        self.motion_predictor = HybridMotionPredictor(input_channels=feature_channels)

        # 【修改点 4】: 实例化 DeformConv2d 层
        # 这一层将使用预测的偏移量来对齐和处理特征
        kernel_size = self.motion_predictor.kernel_size
        self.correction_conv = DeformConv2d(
            in_channels=feature_channels,
            out_channels=feature_channels,  # 输出通道数可以自行决定
            kernel_size=kernel_size,
            padding=(kernel_size - 1) // 2,
            bias=False  # 通常 DeformConv 不使用 bias
        )

    # 【修改点 5】: forward 逻辑大幅简化
    def forward(self, feature_sequence: torch.Tensor,
                delays: torch.Tensor,
                frame_interval: float = 0.1) -> torch.Tensor:
        assert feature_sequence.size(1) == self.num_history_frames, "输入序列长度K与模块初始化不符"

        # print("AFA AFA AFA AFA")
        
        # 1. 调用预测器，获取偏移场和掩码
        offset_and_mask = self.motion_predictor(feature_sequence, delays)

        # 2. 从预测结果中分离 offset 和 mask
        k2 = self.motion_predictor.kernel_size ** 2
        offset = offset_and_mask[:, :2 * k2, :, :]
        # mask 通过 sigmoid 限制在 0-1 之间，控制每个采样点的权重
        mask = torch.sigmoid(offset_and_mask[:, 2 * k2:, :, :])

        # 3. 获取需要被校正的、延迟的特征（即序列中最新的特征）
        f_delayed = feature_sequence[:, -1]

        # 4. 执行可变形卷积进行对齐
        f_primary = self.correction_conv(f_delayed, offset, mask)

        return f_primary


# =============================================================================
# 第二部分：测试函数
# =============================================================================

def test_corrector():
    """一个简单的测试函数，用于验证AsynchronousFeatureCorrector模块是否能正常工作。"""
    print("--- 开始测试 AsynchronousFeatureCorrector ---")

    # 1. 定义超参数
    B = 2
    D = 256
    H = 48
    W = 176
    K = 3

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"使用的设备: {device}")

    # 2. 实例化模型
    model = AsynchronousFeatureCorrector(feature_channels=D, num_history_frames=K).to(device)
    model.eval()

    # 3. 模拟输入数据
    print(f"\n正在生成模拟输入数据...")
    dummy_sequence = torch.randn(B, K, D, H, W).to(device)
    print(f"输入特征序列 'feature_sequence' 形状: {dummy_sequence.shape}")

    # 4. 执行前向传播
    print("\n执行前向传播...")
    with torch.no_grad():
        output_feature = model(dummy_sequence)
    print("前向传播完成！")

    # 5. 验证输出
    print(f"\n输出特征 'output_feature' 形状: {output_feature.shape}")

    expected_shape = (B, D, H, W)
    assert output_feature.shape == expected_shape, f"输出形状错误！期望得到 {expected_shape}, 实际得到 {output_feature.shape}"

    print("\n输出形状正确！模块按预期输出了一个单帧的、补偿后的特征图。")
    print("--- 测试成功！ ---")


if __name__ == '__main__':
    test_corrector()
