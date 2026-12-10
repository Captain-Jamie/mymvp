import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import List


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


class HybridMotionPredictor(nn.Module):
    """混合式运动预测器，架构为：Encoder -> ConvGRU -> Transformer -> Decoder"""

    def __init__(self, input_channels: int, hidden_channels: int = 64,
                 transformer_layers: int = 2, nhead: int = 8):
        super().__init__()
        # (a) 编码器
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
        # (c) Transformer 空间精炼头
        encoder_layer = nn.TransformerEncoderLayer(d_model=hidden_channels, nhead=nhead, batch_first=False,
                                                   dim_feedforward=hidden_channels * 4, dropout=0.1)
        self.transformer_encoder = nn.TransformerEncoder(encoder_layer, num_layers=transformer_layers)
        self.register_parameter('pos_encoder', None)  # 占位，在forward中动态创建
        # (d) 解码器
        self.decoder = nn.Sequential(
            nn.ConvTranspose2d(hidden_channels, hidden_channels, kernel_size=3, stride=2, padding=1, output_padding=1),
            nn.BatchNorm2d(hidden_channels), nn.ReLU(inplace=True),
            nn.ConvTranspose2d(hidden_channels, hidden_channels // 2, kernel_size=3, stride=2, padding=1,
                               output_padding=1), nn.BatchNorm2d(hidden_channels // 2), nn.ReLU(inplace=True),
            nn.ConvTranspose2d(hidden_channels // 2, hidden_channels // 2, kernel_size=3, stride=2, padding=1,
                               output_padding=1), nn.BatchNorm2d(hidden_channels // 2), nn.ReLU(inplace=True)
        )
        self.output_head = nn.Conv2d(hidden_channels // 2, 2, kernel_size=3, padding=1)

    def forward(self, feature_sequence: torch.Tensor) -> torch.Tensor:
        B, K, C, H, W = feature_sequence.shape
        encoded_features = [self.encoder(feature_sequence[:, i]) for i in range(K)]

        h_enc, w_enc = encoded_features[0].shape[-2:]
        h_cur = torch.zeros(B, self.conv_gru_cell.hidden_dim, h_enc, w_enc, device=feature_sequence.device)
        for f_enc in encoded_features:
            h_cur = self.conv_gru_cell(f_enc, h_cur)

        B_t, C_t, H_t, W_t = h_cur.shape

        if self.pos_encoder is None or self.pos_encoder.shape[-2:] != (H_t, W_t):
            # 正确做法：先在正确的设备上创建Tensor，再用nn.Parameter包装
            new_pos_tensor = torch.zeros(1, C_t, H_t, W_t, device=h_cur.device)
            self.pos_encoder = nn.Parameter(new_pos_tensor, requires_grad=True)

        transformer_input = h_cur.flatten(2).permute(2, 0, 1)  # Shape: (H*W, B, C)
        pos_encoding = self.pos_encoder.flatten(2).permute(2, 0, 1)
        transformer_output = self.transformer_encoder(transformer_input + pos_encoding)

        refined_hidden = transformer_output.permute(1, 2, 0).view(B_t, C_t, H_t, W_t)
        decoded_feature = self.decoder(refined_hidden)
        motion_field = self.output_head(decoded_feature)
        return motion_field

    
class SimpleMotionPredictor(nn.Module):
    def __init__(self, input_channels):
        super().__init__()
        # 一个极简的 Encoder-Decoder 结构
        self.encoder = nn.Sequential(
            nn.Conv2d(input_channels * 2, 128, 3, stride=2, padding=1),
            nn.ReLU(),
            nn.Conv2d(128, 256, 3, stride=2, padding=1),
        )
        self.decoder = nn.Sequential(
            nn.ConvTranspose2d(256, 128, 3, stride=2, padding=1, output_padding=1),
            nn.ReLU(),
            nn.ConvTranspose2d(128, 64, 3, stride=2, padding=1, output_padding=1),
        )
        self.output_head = nn.Conv2d(64, 2, kernel_size=3, padding=1)

    def forward(self, feature_sequence: torch.Tensor) -> torch.Tensor:
        # 只使用序列中最新的两帧来做最简单的运动估计
        frame_t_minus_1 = feature_sequence[:, -2]
        frame_t = feature_sequence[:, -1]

        # 拼接两帧作为输入
        x = torch.cat([frame_t_minus_1, frame_t], dim=1)

        # 通过编解码器
        x_enc = self.encoder(x)
        x_dec = self.decoder(x_enc)

        motion_field = self.output_head(x_dec)
        return motion_field

    
class ResidualAttentionModule(nn.Module):
    """一个轻量级的卷积网络，用于生成残差修正项。"""

    def __init__(self, channels: int, num_history: int):
        super().__init__()
        self.input_conv = nn.Conv2d((num_history + 1) * channels, channels, kernel_size=3, padding=1)
        self.res_block = nn.Sequential(nn.Conv2d(channels, channels, 3, padding=1), nn.ReLU(),
                                       nn.Conv2d(channels, channels, 3, padding=1))
        self.output_conv = nn.Conv2d(channels, channels, kernel_size=1)

    def forward(self, primary_feature: torch.Tensor, historical_features: List[torch.Tensor]) -> torch.Tensor:
        combined_feature = torch.cat([primary_feature] + historical_features, dim=1)
        x = F.relu(self.input_conv(combined_feature))
        x = F.relu(x + self.res_block(x))
        return self.output_conv(x)


class AsynchronousFeatureCorrector(nn.Module):
    """顶层模块，执行完整的“主干校正 + 历史残差修正”流程。"""

    def __init__(self, feature_channels: int, num_history_frames: int):
        super().__init__()
        self.motion_predictor = HybridMotionPredictor(input_channels=feature_channels)
        self.residual_attention = ResidualAttentionModule(channels=feature_channels, num_history=num_history_frames - 1)
        self.num_history_frames = num_history_frames

    def warp(self, x: torch.Tensor, flow: torch.Tensor) -> torch.Tensor:
        B, C, H, W = x.size()
        xx = torch.arange(0, W, device=x.device).view(1, -1).repeat(H, 1)
        yy = torch.arange(0, H, device=x.device).view(-1, 1).repeat(1, W)
        grid = torch.stack([xx, yy], dim=0).float()
        grid = grid.unsqueeze(0).repeat(B, 1, 1, 1)

        vgrid = grid + flow
        vgrid[:, 0, :, :] = 2.0 * vgrid[:, 0, :, :].clone() / max(W - 1, 1) - 1.0
        vgrid[:, 1, :, :] = 2.0 * vgrid[:, 1, :, :].clone() / max(H - 1, 1) - 1.0

        vgrid = vgrid.permute(0, 2, 3, 1)
        output = F.grid_sample(x, vgrid, padding_mode='border', align_corners=True)
        return output

    def forward(self, feature_sequence: torch.Tensor,
                delays: torch.Tensor,
                frame_interval: float = 0.1) -> torch.Tensor:
        assert feature_sequence.size(1) == self.num_history_frames, "输入序列长度K与模块初始化不符"

        # 预测的是单位时间间隔内的运动场
        base_motion_field = self.motion_predictor(feature_sequence)
        self.latest_motion_field = base_motion_field

        # 【核心修改】根据实际延迟时间对运动场进行缩放
        # delays 张量 (B*N) 包含了每个车辆的实际延迟（秒）
        # 计算需要补偿多少个 frame_interval
        scaling_factor = delays / frame_interval

        # 将 scaling_factor 的形状从 (B*N,) 调整为 (B*N, 1, 1, 1) 以便和运动场广播
        scaling_factor = scaling_factor.view(-1, 1, 1, 1)

        # 得到针对每个车辆的、缩放后的运动场
        scaled_motion_field = base_motion_field * scaling_factor

        # 获取需要被校正的、延迟的特征（即序列中最新的特征）
        f_delayed = feature_sequence[:, -1]

        # 使用缩放后的运动场进行warp
        f_primary = self.warp(f_delayed, scaled_motion_field)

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
    FRAME_INTERVAL = 0.1

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"使用的设备: {device}")

    # 2. 实例化模型
    model = AsynchronousFeatureCorrector(feature_channels=D, num_history_frames=K).to(device)
    model.eval()

    # 3. 模拟输入数据
    print(f"\n正在生成模拟输入数据...")
    dummy_sequence = torch.randn(B, K, D, H, W).to(device)
    print(f"输入特征序列 'feature_sequence' 形状: {dummy_sequence.shape}")

    dummy_delays = torch.rand(B).to(device) * 0.2 + 0.1
    print(f"输入延迟 'delays' 形状: {dummy_delays.shape}, 示例值: {dummy_delays.cpu().numpy()}")
    print(f"输入帧间隔 'frame_interval': {FRAME_INTERVAL}")

    # 4. 执行前向传播
    print("\n执行前向传播...")
    with torch.no_grad():
        output_feature = model(dummy_sequence, dummy_delays, frame_interval=FRAME_INTERVAL)
    print("前向传播完成！")

    # 5. 验证输出
    print(f"\n输出特征 'output_feature' 形状: {output_feature.shape}")

    expected_shape = (B, D, H, W)
    assert output_feature.shape == expected_shape, f"输出形状错误！期望得到 {expected_shape}, 实际得到 {output_feature.shape}"

    print("\n输出形状正确！模块按预期输出了一个单帧的、补偿后的特征图。")
    print("--- 测试成功！ ---")


if __name__ == '__main__':
    test_corrector()