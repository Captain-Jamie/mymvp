## 用于将DSA替换Swin
## 将DSA变为残差模块

import math
import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision.ops import DeformConv2d


try:
    # 导入您编译的 C++/CUDA 核心算子
    from opencood.models.DSA.dscn import DSCNX, DSCNY
except ImportError as e:
    print("=" * 60)
    print(f"错误：导入 DSA 核心模块失败: {e}")
    print("请确保您已经按照 README.md 成功编译了 C++/CUDA 扩展:")
    print(">>> cd path/to/ops_dscn && python setup.py install")
    print("=" * 60)
    raise


class DSCNPair(nn.Module):
    def __init__(self, d_model, kernel_size, dw_kernel_size, pad, stride, dilation, group):
        super().__init__()
        self.kernel_size = kernel_size
        self.dw_kernel_size = dw_kernel_size
        self.pad = pad
        self.stride = stride
        self.dilation = dilation
        self.group = group
        self.conv0 = nn.Conv2d(d_model, d_model, kernel_size=5, padding=2, groups=d_model)

        self.dscn_x = DSCNX(d_model, kernel_size, dw_kernel_size, stride=stride, pad=pad, dilation=dilation,
                            group=group)  # , offset_scale=0.4)
        self.dscn_y = DSCNY(d_model, kernel_size, dw_kernel_size, stride=stride, pad=pad, dilation=dilation,
                            group=group)  # , offset_scale=0.4)
        self.conv = nn.Conv2d(d_model, d_model, 1)

    def forward(self, x):
        u = x.clone()
        x = self.conv0(x)
        attn = x.permute(0, 2, 3, 1)
        attn = self.dscn_x(attn, x)
        attn = self.dscn_y(attn, x)
        attn = attn.permute(0, 3, 1, 2)
        attn = self.conv(attn)
        return u * attn


# Deformable Spatial Attention (DSA)
class DSA(nn.Module):
    def __init__(self, d_model, kernel_size, dw_kernel_size, pad, stride, dilation, group):
        super().__init__()

        self.proj_1 = nn.Conv2d(d_model, d_model, 1)
        self.activation = nn.GELU()
        self.spatial_gating_unit = DSCNPair(d_model, kernel_size, dw_kernel_size, pad, stride, dilation, group)
        self.proj_2 = nn.Conv2d(d_model, d_model, 1)

    def forward(self, x):
        shorcut = x.clone()
        x = self.proj_1(x)
        x = self.activation(x)
        x = self.spatial_gating_unit(x)
        x = self.proj_2(x)
        x = x + shorcut
        return x
    

class SELayer(nn.Module):
    """
    Squeeze-and-Excite (SE) 模块，用于通道注意力。
    """

    def __init__(self, inp_channels, reduction=4):
        super(SELayer, self).__init__()
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        hidden_dim = max(1, inp_channels // reduction)  # 确保隐藏维度至少为1

        self.fc = nn.Sequential(
            # 使用1x1卷积替代全连接层，更高效
            nn.Conv2d(inp_channels, hidden_dim, 1, bias=False),
            nn.SiLU(),  # SiLU (Swish) 激活函数, V3/V4 推荐
            nn.Conv2d(hidden_dim, inp_channels, 1, bias=False),
            nn.Sigmoid()
        )

    def forward(self, x):
        b, c, _, _ = x.size()
        y = self.avg_pool(x)
        y = self.fc(y)
        return x * y


class EfficientDownBlock(nn.Module):
    """
    高效的下采样模块 (用于Encoder)
    融合了 V1 (深度可分离), V3 (SE), V4 (大核)
    """

    def __init__(self, in_c, out_c, kernel_size=5, stride=2, use_se=True):
        super().__init__()
        padding = kernel_size // 2

        # 1. 深度卷积 (V1 + V4: k=5, s=2)
        self.dw_conv = nn.Conv2d(in_c, in_c, kernel_size, stride, padding, groups=in_c, bias=False)
        self.dw_norm = nn.GroupNorm(32 if in_c % 32 == 0 else 1, in_c)  # 优先用GroupNorm

        # 2. SE 模块 (V3)
        self.use_se = use_se
        if self.use_se:
            self.se = SELayer(in_c)

        # 3. 逐点卷积 (V1: k=1, s=1)，用于降维
        self.pw_conv = nn.Conv2d(in_c, out_c, 1, 1, 0, bias=False)
        self.pw_norm = nn.GroupNorm(16 if out_c % 16 == 0 else 1, out_c)

        self.act = nn.SiLU(inplace=True)

    def forward(self, x):
        # V1+V4
        x = self.dw_conv(x)
        x = self.dw_norm(x)

        # V3
        if self.use_se:
            x = self.se(x)

        # V1
        x = self.pw_conv(x)
        x = self.pw_norm(x)
        x = self.act(x)
        return x


class EfficientUpBlock(nn.Module):
    """
    高效的上采样模块 (用于Decoder)
    使用 "Upsample + 高效卷积" 代替昂贵的 "转置卷积"
    """

    def __init__(self, in_c, out_c, kernel_size=5, use_se=True):
        super().__init__()

        # 1. 上采样 (几乎无计算量)
        self.upsample = nn.Upsample(scale_factor=2, mode='bilinear', align_corners=False)

        # 2. 卷积 (使用 V1+V3+V4 思想, 但 stride=1)
        padding = kernel_size // 2

        # (这里我们用一个简化的卷积块来处理上采样后的特征)
        self.dw_conv = nn.Conv2d(in_c, in_c, kernel_size, 1, padding, groups=in_c, bias=False)
        self.dw_norm = nn.GroupNorm(32 if in_c % 32 == 0 else 1, in_c)

        self.use_se = use_se
        if self.use_se:
            self.se = SELayer(in_c)

        self.pw_conv = nn.Conv2d(in_c, out_c, 1, 1, 0, bias=False)
        self.pw_norm = nn.GroupNorm(16 if out_c % 16 == 0 else 1, out_c)

        self.act = nn.SiLU(inplace=True)

    def forward(self, x):
        x = self.upsample(x)

        x = self.dw_conv(x)
        x = self.dw_norm(x)
        if self.use_se:
            x = self.se(x)
        x = self.pw_conv(x)
        x = self.pw_norm(x)
        x = self.act(x)
        return x


class FiLMLikeNorm2d(nn.Module):
    """
    (无修改) 频道归一化 + 可选 FiLM。
    """

    def __init__(self, num_channels: int, eps: float = 1e-5, affine: bool = True):
        super().__init__()
        self.norm = nn.GroupNorm(1, num_channels, eps=eps, affine=affine)

    def forward(self, x: torch.Tensor, gamma: torch.Tensor = None, beta: torch.Tensor = None):
        x = self.norm(x)
        if gamma is not None and beta is not None:
            x = x * gamma + beta
        return x


class CTSSMBlock(nn.Module):
    """
    单个 CT-SSM 时序块 (已优化)
    """

    def __init__(self, channels: int):
        super().__init__()
        self.C = channels
        self.lambda_raw = nn.Parameter(torch.randn(channels) * 0.1 - 2.0)  # 初始值偏向更小的衰减
        self.B = nn.Parameter(torch.randn(channels) * 0.02)
        self.Cr = nn.Parameter(torch.randn(channels) * 0.02)
        self.D = nn.Parameter(torch.ones(channels))

        self.in_proj = nn.Conv2d(channels, channels, kernel_size=1)
        self.gate_proj = nn.Conv2d(channels, channels, kernel_size=1)

        self.norm = FiLMLikeNorm2d(channels)
        self.mix = nn.Sequential(
            nn.Conv2d(channels, channels * 2, kernel_size=1),
            nn.GLU(dim=1),
            nn.Conv2d(channels, channels, kernel_size=1)
        )

    def forward(self,
                x_seq: torch.Tensor,
                # 【优化点 1】输入从 batch 级标量延时 t -> 逐帧时间差 delta_t
                delays_per_frame: torch.Tensor,  # [B, K] (秒)，每帧相对上一帧的时间差
                gamma: torch.Tensor = None,
                beta: torch.Tensor = None
                ) -> torch.Tensor:
        B, K, C, H, W = x_seq.shape
        assert C == self.C

        x_flat = x_seq.view(B * K, C, H, W)
        x_proj = self.in_proj(x_flat)
        g_proj = self.gate_proj(x_flat)
        g = torch.sigmoid(g_proj)
        xg = (x_proj * g).view(B, K, C, H, W)

        # 【优化点 2】确保数值稳定，并在循环外计算以提高效率
        lam = F.softplus(self.lambda_raw).clamp(max=5.0)  # 上限裁剪防止 exp(-inf)
        lam_reshaped = lam.view(1, C, 1, 1)

        Bv = self.B.view(1, C, 1, 1)
        Cr = self.Cr.view(1, C, 1, 1)
        Dv = self.D.view(1, C, 1, 1)

        s = torch.zeros(B, C, H, W, device=x_seq.device, dtype=x_seq.dtype)
        y_outputs = []
        for i in range(K):
            # 【优化点 1】使用逐帧时间差 dt 计算当前步的衰减系数 alpha
            dt = delays_per_frame[:, i].view(B, 1, 1, 1)
            # 【优化点 2】计算 alpha 并裁剪下限，防止梯度消失
            alpha = torch.exp(-lam_reshaped * dt).clamp(min=0.01)

            xi = xg[:, i]
            s = alpha * s + Bv * xi
            yi = Cr * s + Dv * xi
            y_outputs.append(yi)

        # 聚合策略：这里仍然使用平均，但只取最后一步的输出是更常见的做法
        y = sum(y_outputs) / K
        # 另一个选择: y = y_outputs[-1]

        y = self.norm(y, gamma, beta)
        y = y + self.mix(y)
        return y


class CTSSMAggregator(nn.Module):
    """
    两层 CT-SSM 堆叠的时序聚合器 (已适配优化)
    """

    def __init__(self, channels: int, num_blocks: int = 2):
        super().__init__()
        self.blocks = nn.ModuleList([CTSSMBlock(channels) for _ in range(num_blocks)])

    def forward(self,
                x_seq: torch.Tensor,
                delays_per_frame: torch.Tensor,  # [B, K]
                gamma: torch.Tensor = None,
                beta: torch.Tensor = None
                ) -> torch.Tensor:
        y = x_seq
        out = None
        for blk in self.blocks:
            # 传递逐帧时间差
            out = blk(y, delays_per_frame, gamma, beta)
            # 改进的残差回灌策略（门控融合会更优，这里先用加法融合）
            # 避免直接覆盖信息
            y = torch.cat([y[:, :-1], (y[:, -1] + out).unsqueeze(1)], dim=1)
        return out


class LearnableFourierFeatures(nn.Module):
    """(无修改)"""

    def __init__(self, embed_dim: int, sigma: float = 1.0):
        super().__init__()
        if embed_dim % 2 != 0:
            raise ValueError(f"embed_dim must be even, but got {embed_dim}")
        half_dim = embed_dim // 2
        self.W = nn.Parameter(torch.randn(1, half_dim) * sigma, requires_grad=True)
        self.B = nn.Parameter(torch.randn(1, half_dim) * 2 * torch.pi, requires_grad=True)

    def forward(self, t: torch.Tensor) -> torch.Tensor:
        t_proj = 2 * torch.pi * t @ self.W + self.B
        return torch.cat([torch.sin(t_proj), torch.cos(t_proj)], dim=-1)


class TimeEncoderFiLM(nn.Module):
    """(无修改)"""

    def __init__(self, time_embed_dim: int, feature_channels: int):
        super().__init__()
        self.lff = LearnableFourierFeatures(embed_dim=time_embed_dim)
        self.mlp = nn.Sequential(
            nn.Linear(time_embed_dim, feature_channels),
            nn.ReLU(),
            nn.Linear(feature_channels, 2 * feature_channels)
        )

    def forward(self, delays: torch.Tensor) -> (torch.Tensor, torch.Tensor):
        t = delays.unsqueeze(-1)
        embedding = self.lff(t)
        modulation = self.mlp(embedding)
        gamma, beta = modulation.chunk(2, dim=-1)
        return gamma.unsqueeze(-1).unsqueeze(-1), beta.unsqueeze(-1).unsqueeze(-1)


class HybridMotionPredictor(nn.Module):
    """混合式运动预测器 (已优化以适配新的SwinRefiner)"""

    def __init__(self, input_channels: int,
                 hidden_channels: int = 64,
                 time_embed_dim: int = 64,
                 dsa_kernel_size: int = 11,
                 dsa_dw_kernel_size: int = 5,
                 dsa_groups: int = 1):
        super().__init__()
        self.time_encoder = TimeEncoderFiLM(time_embed_dim, input_channels)

        encoder_layers = nn.Sequential(
            # (B, 256, H, W) -> (B, 32, H/2, W/2)
            EfficientDownBlock(input_channels, hidden_channels // 2, kernel_size=5, stride=2, use_se=True),

            # (B, 32, H/2, W/2) -> (B, 64, H/4, W/4)
            EfficientDownBlock(hidden_channels // 2, hidden_channels, kernel_size=5, stride=2, use_se=True),

            # (B, 64, H/4, W/4) -> (B, 64, H/8, W/8)
            EfficientDownBlock(hidden_channels, hidden_channels, kernel_size=5, stride=2, use_se=True)
        )

        decoder_layers = nn.Sequential(
            # (B, 64, H/8, W/8) -> (B, 64, H/4, W/4)
            EfficientUpBlock(hidden_channels, hidden_channels, kernel_size=5, use_se=True),

            # (B, 64, H/4, W/4) -> (B, 32, H/2, W/2)
            EfficientUpBlock(hidden_channels, hidden_channels // 2, kernel_size=5, use_se=True),

            # (B, 32, H/2, W/2) -> (B, 32, H, W)
            EfficientUpBlock(hidden_channels // 2, hidden_channels // 2, kernel_size=5, use_se=True)
        )

        self.encoder = self._replace_bn_with_gn(encoder_layers)
        self.decoder = self._replace_bn_with_gn(decoder_layers)

        self.temporal_aggregator = CTSSMAggregator(hidden_channels, num_blocks=2)

        self.film_proj_gamma = nn.Conv2d(input_channels, hidden_channels, kernel_size=1)
        self.film_proj_beta = nn.Conv2d(input_channels, hidden_channels, kernel_size=1)

        # 自动计算 padding 以保持 H/W 不变
        dsa_padding = dsa_kernel_size // 2

        # 【改动】使用 DSA 模块替换 SwinTransformerRefiner
        self.spatial_refiner = DSA(
            d_model=hidden_channels,  # 通道数
            kernel_size=dsa_kernel_size,  # 条带核大小
            dw_kernel_size=dsa_dw_kernel_size,  # 你的 DSCNPair 里的 conv0 内核大小
            pad=dsa_padding,  # 自动计算的 padding
            stride=1,  # 必须为1，Swin也是保持分辨率
            dilation=1,  # 保持为1
            group=dsa_groups  # 组数
        )

        self.kernel_size = 3
        self.output_head = nn.Conv2d(
            hidden_channels // 2,
            2 * self.kernel_size * self.kernel_size + self.kernel_size * self.kernel_size,
            kernel_size=3,
            padding=1
        )

        self._init_output_head()

    @staticmethod
    def _replace_bn_with_gn(module, num_groups=32):
        for name, child in module.named_children():
            if isinstance(child, nn.BatchNorm2d):
                num_channels = child.num_features
                if num_channels % num_groups != 0:
                    for i in range(num_groups, 0, -1):
                        if num_channels % i == 0:
                            num_groups = i
                            break
                setattr(module, name, nn.GroupNorm(num_groups, num_channels))
            else:
                HybridMotionPredictor._replace_bn_with_gn(child, num_groups)
        return module

    def _init_output_head(self):
        nn.init.zeros_(self.output_head.weight)
        nn.init.zeros_(self.output_head.bias)
        with torch.no_grad():
            k2 = self.kernel_size ** 2
            self.output_head.bias[2 * k2:] = 2.0

    def forward(self, feature_sequence: torch.Tensor,
                delays_total: torch.Tensor,
                delays_per_frame: torch.Tensor
                ) -> torch.Tensor:
        B, K, C, H, W = feature_sequence.shape

        gamma, beta = self.time_encoder(delays_total)

        encoded_frames = []
        for i in range(K):
            modulated = feature_sequence[:, i] * gamma + beta
            encoded = self.encoder(modulated)
            encoded_frames.append(encoded)
        x_seq = torch.stack(encoded_frames, dim=1)

        gamma_hid = self.film_proj_gamma(gamma)
        beta_hid = self.film_proj_beta(beta)

        h_cur = self.temporal_aggregator(x_seq, delays_per_frame, gamma=gamma_hid, beta=beta_hid)

        refined_hidden = self.spatial_refiner(h_cur) + h_cur

        decoded_feature = self.decoder(refined_hidden)
        offset_and_mask = self.output_head(decoded_feature)

        return offset_and_mask


class AsynchronousFeatureCorrector(nn.Module):
    """顶层模块 (已适配优化)"""

    def __init__(self, feature_channels: int, num_history_frames: int):
        super().__init__()
        self.num_history_frames = num_history_frames
        self.motion_predictor = HybridMotionPredictor(input_channels=feature_channels)

        kernel_size = self.motion_predictor.kernel_size
        self.correction_conv = DeformConv2d(
            in_channels=feature_channels,
            out_channels=feature_channels,
            kernel_size=kernel_size,
            padding=(kernel_size - 1) // 2,
            bias=False
        )

    def forward(self,
                feature_sequence: torch.Tensor,
                delays_total: torch.Tensor,  # [B], 最新一帧的总延迟
                delays_per_frame: torch.Tensor,  # [B, K], 序列中每帧的时间间隔
                is_training: bool = False) -> torch.Tensor:
        assert feature_sequence.size(1) == self.num_history_frames, "Input sequence length K does not match."

        offset_and_mask = self.motion_predictor(feature_sequence, delays_total, delays_per_frame)

        k2 = self.motion_predictor.kernel_size ** 2
        offset = offset_and_mask[:, :2 * k2, :, :]
        mask = torch.sigmoid(offset_and_mask[:, 2 * k2:, :, :])

        f_delayed = feature_sequence[:, -1]
        f_primary = self.correction_conv(f_delayed, offset, mask)

        if is_training:
            return f_primary, offset, mask
        else:
            return f_primary


# =============================================================================
# 第二部分：更新后的测试函数
# =============================================================================
def test_corrector():
    print("--- 开始测试优化后的 AsynchronousFeatureCorrector ---")

    B, D, H, W, K = 2, 256, 96, 352, 3
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"使用的设备: {device}")

    model = AsynchronousFeatureCorrector(feature_channels=D, num_history_frames=K).to(device)
    model.eval()

    print(f"\n正在生成模拟输入数据...")
    dummy_sequence = torch.randn(B, K, D, H, W).to(device)
    print(f"输入特征序列 'feature_sequence' 形状: {dummy_sequence.shape}")

    # 生成两种延迟数据
    # 1. 总延迟 (用于 FiLM): 最新一帧相对当前时间的延迟
    dummy_delays_total = torch.rand(B).to(device) * 0.4 + 0.1  # 100ms-500ms
    print(f"输入总时延 'delays_total' 形状: {dummy_delays_total.shape}")

    # 2. 逐帧时间差 (用于 CT-SSM): 序列内每帧之间的时间间隔
    # 假设帧率为10Hz, 即间隔0.1s。可以加入一些随机抖动。
    base_interval = 0.1
    # 注意: 序列是 [t-2, t-1, t], 对应的间隔是 [t - (t-1)], [(t-1) - (t-2)]
    # 在扫描时，我们通常是从最旧的帧开始，所以间隔应该是正的。
    # 这里我们模拟一个 [B, K] 的张量，表示每帧相对“上一帧”的间隔
    dummy_delays_per_frame = torch.normal(mean=base_interval, std=0.01, size=(B, K)).to(device).abs()
    print(f"输入逐帧时延 'delays_per_frame' 形状: {dummy_delays_per_frame.shape}")

    print("\n执行前向传播...")
    with torch.no_grad():
        output_feature = model(dummy_sequence, dummy_delays_total, dummy_delays_per_frame)
    print("前向传播完成！")

    print(f"\n输出特征 'output_feature' 形状: {output_feature.shape}")
    expected_shape = (B, D, H, W)
    assert output_feature.shape == expected_shape, f"输出形状错误！期望 {expected_shape}, 实际 {output_feature.shape}"

    print("\n输出形状正确！")
    print("--- 测试成功！ ---")


if __name__ == '__main__':
    # 将 D 改为 256 以匹配测试函数
    test_corrector()