# 用于改进跳跃连接

from typing import Tuple, Any

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor
from torchvision.ops import DeformConv2d
from opencood.models.DSA.dscn import DSCNX, DSCNY


class CoarseFineOffsetHead(nn.Module):
    """
    Coarse-to-Fine Offset 预测头（带门控融合）
    输入:
      feat_coarse: [B,C,Hc,Wc]  (例如 H/4)
      feat_fine:   [B,C,H,W]    (例如 H)
    输出:
      offset: [B, 2*k2, H, W]
      mask:   [B,   k2, H, W]
    """
    def __init__(self, in_channels_coarse, in_channels_fine, kernel_size=3):
        super().__init__()
        self.kernel_size = kernel_size
        k2 = kernel_size * kernel_size

        # 粗层头
        self.head_coarse = nn.Conv2d(in_channels_coarse, 2 * k2 + k2, kernel_size=3, padding=1)
        # 细层头
        self.head_fine   = nn.Conv2d(in_channels_fine, 2 * k2 + k2, kernel_size=3, padding=1)
        # 门控
        self.gate = nn.Sequential(
            nn.Conv2d(in_channels_fine, in_channels_fine // 2, kernel_size=1),
            nn.SiLU(inplace=True),
            nn.Conv2d(in_channels_fine // 2, 1, kernel_size=1),
            nn.Sigmoid()  # g ∈ [0,1]
        )

        self._init_head(self.head_coarse)
        self._init_head(self.head_fine)

    def _init_head(self, head):
        nn.init.zeros_(head.weight)
        nn.init.zeros_(head.bias)
        with torch.no_grad():
            k2 = self.kernel_size ** 2
            head.bias[2 * k2:] = 2.0  # 初始偏置让mask更保守

    def forward(self, feat_coarse: torch.Tensor, feat_fine: torch.Tensor) -> (torch.Tensor, torch.Tensor):
        B, Cc, Hc, Wc = feat_coarse.shape
        B, Cf, H,  W  = feat_fine.shape
        k2 = self.kernel_size ** 2

        out_c = self.head_coarse(feat_coarse)  # [B, 3*k2, Hc, Wc]
        out_f = self.head_fine(feat_fine)      # [B, 3*k2, H, W]

        offset_c, mask_c = out_c[:, :2*k2], out_c[:, 2*k2:]
        offset_f, mask_f = out_f[:, :2*k2], out_f[:, 2*k2:]

        # 上采样 coarse 到 fine 的分辨率
        offset_c_up = F.interpolate(offset_c, size=(H, W), mode='bilinear', align_corners=False)
        mask_c_up   = torch.sigmoid(F.interpolate(mask_c, size=(H, W), mode='bilinear', align_corners=False))
        mask_f      = torch.sigmoid(mask_f)

        # 可学习门控
        g = self.gate(feat_fine)  # [B,1,H,W]

        # 融合：offset = offset_f + g * offset_c_up
        offset = offset_f + g * offset_c_up
        # 融合：mask = sigmoid( w_f*mask_f + w_c*mask_c_up )，这里简单取平均或再加一层学得权重
        mask   = torch.clamp(0.5 * (mask_f + mask_c_up), 0.0, 1.0)

        return offset, mask


# 正则项接口（训练时调用）
def offset_smoothness_loss(offset: torch.Tensor, weight: float = 1.0) -> torch.Tensor:
    """
    对 offset 做 TV 平滑正则。offset: [B,2*k2,H,W]
    """
    dx = torch.abs(offset[:, :, 1:, :] - offset[:, :, :-1, :]).mean()
    dy = torch.abs(offset[:, :, :, 1:] - offset[:, :, :, :-1]).mean()
    return weight * (dx + dy)

def offset_magnitude_loss(offset: torch.Tensor, weight: float = 1.0, max_allow: float = None) -> torch.Tensor:
    """
    对 offset 幅度进行约束。可选 max_allow 作为软阈值。
    """
    mag = torch.sqrt(offset.pow(2).sum(dim=1))  # [B,H,W] (2*k2 合并后也可先reshape每位置向量再求范数)
    if max_allow is not None:
        # Soft penalty above max_allow
        penalty = F.relu(mag - max_allow).mean()
        return weight * penalty
    else:
        return weight * mag.mean()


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


class CTSSMBlockSeq2Seq(nn.Module):
    """
    Seq-to-Seq CT-SSM：对序列中每一帧进行状态更新并输出对应帧的结果。
    输入:  x_seq [B, K, C, H, W]
    输出:  y_seq [B, K, C, H, W]
    """
    def __init__(self, channels: int):
        super().__init__()
        self.C = channels
        self.lambda_raw = nn.Parameter(torch.randn(channels) * 0.1 - 2.0)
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
                x_seq: torch.Tensor,          # [B, K, C, H, W]
                delays_per_frame: torch.Tensor, # [B, K]
                gamma: torch.Tensor = None,   # [B, C, 1, 1] (hidden FiLM gamma)
                beta: torch.Tensor = None     # [B, C, 1, 1] (hidden FiLM beta)
                ) -> torch.Tensor:
        B, K, C, H, W = x_seq.shape
        assert C == self.C

        # 预计算
        x_flat = x_seq.view(B * K, C, H, W)
        x_proj = self.in_proj(x_flat)
        g_proj = self.gate_proj(x_flat)
        g = torch.sigmoid(g_proj)
        xg = (x_proj * g).view(B, K, C, H, W)

        lam = F.softplus(self.lambda_raw).clamp(min=1e-5, max=5.0).view(1, C, 1, 1)
        Bv = self.B.view(1, C, 1, 1)
        Cr = self.Cr.view(1, C, 1, 1)
        Dv = self.D.view(1, C, 1, 1)

        # 状态累积与逐帧输出
        s = torch.zeros(B, C, H, W, device=x_seq.device, dtype=x_seq.dtype)
        y_list = []
        for i in range(K):
            dt = delays_per_frame[:, i].view(B, 1, 1, 1)
            alpha = torch.exp(-lam * dt).clamp(min=0.01, max=0.99)
            xi = xg[:, i]  # [B, C, H, W]
            s = alpha * s + Bv * xi
            yi = Cr * s + Dv * xi
            # 隐藏FiLM归一化与短残差
            yi = self.norm(yi, gamma, beta)
            yi = yi + self.mix(yi)
            y_list.append(yi)

        y_seq = torch.stack(y_list, dim=1)  # [B, K, C, H, W]
        return y_seq


class CTSSMAggregatorSeq2Seq(nn.Module):
    """
    多层 Seq-to-Seq CT-SSM 堆叠与帧级注意力汇聚。
    输出: h_cur [B, C, H, W]
    """
    def __init__(self, channels: int, num_blocks: int = 2, attn_hidden: int = 64):
        super().__init__()
        self.blocks = nn.ModuleList([CTSSMBlockSeq2Seq(channels) for _ in range(num_blocks)])
        # 轻量帧级注意力：根据每帧特征与Δt生成权重
        self.attn_mlp = nn.Sequential(
            nn.Conv2d(channels, attn_hidden, kernel_size=1),
            nn.SiLU(inplace=True),
            nn.Conv2d(attn_hidden, 1, kernel_size=1)  # 输出每帧的打分图，再做空间平均
        )

    def forward(self,
                x_seq: torch.Tensor,            # [B, K, C, H, W]
                delays_per_frame: torch.Tensor, # [B, K]
                gamma: torch.Tensor = None,     # [B, C, 1, 1]
                beta: torch.Tensor = None       # [B, C, 1, 1]
                ) -> torch.Tensor:
        y = x_seq
        for blk in self.blocks:
            y = blk(y, delays_per_frame, gamma, beta)  # 仍是 [B,K,C,H,W]

        # 帧级注意力权重：结合Δt（延迟越大，权重可以适度降低）
        B, K, C, H, W = y.shape
        # 计算每帧分数：对空间做平均得到标量分数
        scores = []
        for i in range(K):
            si = self.attn_mlp(y[:, i])      # [B,1,H,W]
            si = si.mean(dim=(2, 3))         # [B,1] 空间平均
            # 融合Δt：例如用负比例降低权重，或用小MLP映射（这里给一个简单线性衰减示例）
            dt = delays_per_frame[:, i:i+1]  # [B,1]
            si = si - 0.5 * dt               # 延迟越大，分数略减
            scores.append(si)
        scores = torch.stack(scores, dim=1)  # [B,K,1]
        attn = torch.softmax(scores, dim=1)  # [B,K,1]

        # 汇聚得到单帧隐藏特征 h_cur
        attn_y = (y * attn.view(B, K, 1, 1, 1)).sum(dim=1)  # [B,C,H,W]
        return attn_y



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


class TimeEncoderFiLMPerFrame(nn.Module):
    """
    逐帧 FiLM：对每一帧的 Δt_i 生成 γ_i/β_i
    输入: delays_per_frame [B,K]
    输出: gamma_seq [B,K,C], beta_seq [B,K,C] (在使用时再unsqueeze到 [B,K,C,1,1])
    """
    def __init__(self, time_embed_dim: int, feature_channels: int):
        super().__init__()
        self.lff = LearnableFourierFeatures(embed_dim=time_embed_dim)
        self.mlp = nn.Sequential(
            nn.Linear(time_embed_dim, feature_channels),
            nn.ReLU(),
            nn.Linear(feature_channels, 2 * feature_channels)
        )

    def forward(self, delays_per_frame: torch.Tensor) -> (torch.Tensor, torch.Tensor):
        # delays_per_frame: [B,K]
        B, K = delays_per_frame.shape
        t = delays_per_frame.view(B * K, 1)   # [B*K,1]
        embedding = self.lff(t)               # [B*K, time_embed_dim]
        modulation = self.mlp(embedding)      # [B*K, 2C]
        gamma, beta = modulation.chunk(2, dim=-1)
        gamma = gamma.view(B, K, -1)          # [B,K,C]
        beta = beta.view(B, K, -1)            # [B,K,C]
        return gamma, beta


def apply_framewise_film_to_sequence(feature_sequence: torch.Tensor,
                                     gamma_seq: torch.Tensor,
                                     beta_seq: torch.Tensor) -> torch.Tensor:
    """
    对序列的每一帧应用对应的 FiLM 调制
    feature_sequence: [B,K,C,H,W]
    gamma_seq, beta_seq: [B,K,C]
    return: [B,K,C,H,W]
    """
    B, K, C, H, W = feature_sequence.shape
    gamma_ = gamma_seq.unsqueeze(-1).unsqueeze(-1)  # [B,K,C,1,1]
    beta_ = beta_seq.unsqueeze(-1).unsqueeze(-1)    # [B,K,C,1,1]
    return feature_sequence * gamma_ + beta_


class ChannelGate(nn.Module):
    """
    轻量级通道门控模块 (SE-Net 的简化版)
    输入: [B,C,H,W]
    输出: [B,C,1,1] (0到1之间的权重)
    """
    def __init__(self, in_channels, reduction=4):
        super(ChannelGate, self).__init__()
        # 确保隐藏维度至少为16，或者 in_channels // reduction
        hidden_dim = max(16, in_channels // reduction)

        self.gate_mlp = nn.Sequential(
            # 1. 全局平均池化 (GAP)
            nn.AdaptiveAvgPool2d(1),
            # 2. 1x1 卷积 (Squeeze)
            nn.Conv2d(in_channels, hidden_dim, 1, bias=False),
            nn.SiLU(inplace=True),
            # 3. 1x1 卷积 (Excite)
            nn.Conv2d(hidden_dim, in_channels, 1, bias=False),
            # 4. Sigmoid 激活
            nn.Sigmoid()
        )

    def forward(self, x):
        # x 的形状是 [B,C,H,W]
        # self.gate_mlp(x) 的形状是 [B,C,1,1]
        return self.gate_mlp(x)


class HybridMotionPredictor(nn.Module):
    """
    混合式运动预测器 (V5: 已集成 非线性瓶颈适配 + 鲁棒门控加法 融合)
    """

    def __init__(self, input_channels: int,
                 hidden_channels: int = 64,
                 time_embed_dim: int = 64,
                 dsa_kernel_size: int = 11,
                 dsa_dw_kernel_size: int = 5,
                 dsa_groups: int = 1):
        super().__init__()

        C_mid = hidden_channels // 2  # (例如 32)
        C_hid = hidden_channels  # (例如 64)

        self.time_encoder_per_frame = TimeEncoderFiLMPerFrame(time_embed_dim, input_channels)

        # 1. Encoder (保持拆分)
        self.enc1 = EfficientDownBlock(input_channels, C_mid, kernel_size=5, stride=2, use_se=True)  # H -> H/2 (C_mid)
        self.enc2 = EfficientDownBlock(C_mid, C_hid, kernel_size=5, stride=2, use_se=True)  # H/2 -> H/4 (C_hid)
        self.enc3 = EfficientDownBlock(C_hid, C_hid, kernel_size=5, stride=2, use_se=True)  # H/4 -> H/8 (C_hid)

        # 2. Decoder (保持原始通道数)
        self.up1 = EfficientUpBlock(C_hid, C_hid, kernel_size=5, use_se=True)  # H/8 -> H/4
        self.up2 = EfficientUpBlock(C_hid, C_mid, kernel_size=5, use_se=True)  # H/4 -> H/2
        self.up3 = EfficientUpBlock(C_mid, C_mid, kernel_size=5, use_se=True)  # H/2 -> H

        # -----------------------------------------------------------------
        # 3. <--- 关键修改 (建议 1) --->
        #    使用 C -> C/2 -> C 的非线性瓶颈作为适配层
        # -----------------------------------------------------------------

        # H/4 (enc2) 的适配器 (C_hid -> C_hid/2 -> C_hid)
        self.skip_h4_reduce = nn.Sequential(
            nn.Conv2d(C_hid, C_hid // 2, 1, 1, 0, bias=False),
            nn.SiLU(inplace=True),
            nn.Conv2d(C_hid // 2, C_hid, 1, 1, 0, bias=False)
        )
        self.gate_h4 = ChannelGate(C_hid)  # 门控层 (输入仍为 C_hid)

        # H/2 (enc1) 的适配器 (C_mid -> C_mid/2 -> C_mid)
        self.skip_h2_reduce = nn.Sequential(
            nn.Conv2d(C_mid, C_mid // 2, 1, 1, 0, bias=False),
            nn.SiLU(inplace=True),
            nn.Conv2d(C_mid // 2, C_mid, 1, 1, 0, bias=False)
        )
        self.gate_h2 = ChannelGate(C_mid)  # 门控层 (输入仍为 C_mid)

        # 4. 时序与空间模块 (保持不变)
        self.temporal_aggregator = CTSSMAggregatorSeq2Seq(C_hid, num_blocks=2)
        self.film_proj_gamma = nn.Conv2d(input_channels, C_hid, kernel_size=1)
        self.film_proj_beta = nn.Conv2d(input_channels, C_hid, kernel_size=1)

        # 自动计算 padding 以保持 H/W 不变
        dsa_padding = dsa_kernel_size // 2

        self.spatial_refiner = DSA(
            d_model=hidden_channels,  # 通道数
            kernel_size=dsa_kernel_size,  # 条带核大小
            dw_kernel_size=dsa_dw_kernel_size,  # 你的 DSCNPair 里的 conv0 内核大小
            pad=dsa_padding,  # 自动计算的 padding
            stride=1,  # 必须为1，Swin也是保持分辨率
            dilation=1,  # 保持为1
            group=dsa_groups  # 组数
        )

        # 5. Offset Head (保持原始通道数)
        self.cf_head = CoarseFineOffsetHead(
            in_channels_coarse=C_hid,  # H/4 特征仍是 C_hid
            in_channels_fine=C_mid,  # H 特征仍是 C_mid
            kernel_size=3
        )

    def forward(self,
                feature_sequence: torch.Tensor,  # [B,K,C,H,W]
                delays_total: torch.Tensor,  # [B]
                delays_per_frame: torch.Tensor  # [B,K]
                ) -> Tuple[torch.Tensor, torch.Tensor]:
        B, K, C, H, W = feature_sequence.shape

        gamma_seq_in, beta_seq_in = self.time_encoder_per_frame(delays_per_frame)
        modulated_seq = apply_framewise_film_to_sequence(feature_sequence,
                                                         gamma_seq_in,
                                                         beta_seq_in)

        # ===== 1. 编码 (暂存最后一帧的跳跃特征) =====
        encoded_frames_h8 = []
        skip_features_h2 = None  # H/2 特征
        skip_features_h4 = None  # H/4 特征

        for i in range(K):
            frame = modulated_seq[:, i]
            feat_h2 = self.enc1(frame)
            feat_h4 = self.enc2(feat_h2)
            feat_h8 = self.enc3(feat_h4)
            encoded_frames_h8.append(feat_h8)

            if i == K - 1:
                skip_features_h2 = feat_h2  # [B, C_mid, H/2, W/2]
                skip_features_h4 = feat_h4  # [B, C_hid, H/4, W/4]

        x_seq = torch.stack(encoded_frames_h8, dim=1)

        # ===== 2. 时序与空间精炼 (在 H/8 瓶颈) =====
        gamma_mean = gamma_seq_in.mean(dim=1).unsqueeze(-1).unsqueeze(-1)
        beta_mean = beta_seq_in.mean(dim=1).unsqueeze(-1).unsqueeze(-1)
        gamma_hid = self.film_proj_gamma(gamma_mean)
        beta_hid = self.film_proj_beta(beta_mean)

        h_cur = self.temporal_aggregator(x_seq, delays_per_frame,
                                         gamma=gamma_hid, beta=beta_hid)

        # [!!!] 别忘了修复这个 BUG！
        refined_hidden = self.spatial_refiner(h_cur) + h_cur  # <-- 加法残差

        # -----------------------------------------------------------------
        # 3. <--- 关键修改 (建议 3) --->
        #    Decoder (使用 '鲁棒的门控加法' 融合)
        # -----------------------------------------------------------------

        # H/8 -> H/4
        feat_up_h4 = self.up1(refined_hidden)  # [B,C_hid,H/4,W/4]

        # <--- V3 融合逻辑 (H/4) --->
        skip_h4_adapted = self.skip_h4_reduce(skip_features_h4)  # 1. 适配 (C->C/2->C)
        gate_weights_h4 = self.gate_h4(skip_features_h4)  # 2. 门控 (基于原始 skip)

        # 3. 融合 (feat_up + skip + gate*skip)
        feat_h4_combined = feat_up_h4 + skip_h4_adapted + (gate_weights_h4 * skip_h4_adapted)

        # H/4 -> H/2
        feat_up_h2 = self.up2(feat_h4_combined)  # [B,C_mid,H/2,W/2]

        # <--- V3 融合逻辑 (H/2) --->
        skip_h2_adapted = self.skip_h2_reduce(skip_features_h2)  # 1. 适配 (C->C/2->C)
        gate_weights_h2 = self.gate_h2(skip_features_h2)  # 2. 门控 (基于原始 skip)

        # 3. 融合 (feat_up + skip + gate*skip)
        feat_h2_combined = feat_up_h2 + skip_h2_adapted + (gate_weights_h2 * skip_h2_adapted)

        # H/2 -> H
        decoded_feature = self.up3(feat_h2_combined)  # [B,C_mid,H,W]

        # ===== 4. Coarse-to-Fine Offset 融合 =====
        offset, mask = self.cf_head(feat_h4_combined, decoded_feature)

        return offset, mask


class AsynchronousFeatureCorrector(nn.Module):
    """顶层模块 (已适配优化)"""

    def __init__(self, feature_channels: int, num_history_frames: int):
        super().__init__()
        self.num_history_frames = num_history_frames
        self.motion_predictor = HybridMotionPredictor(input_channels=feature_channels)

        kernel_size = self.motion_predictor.cf_head.kernel_size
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
                is_training: bool = False) -> Tuple[Any, Any, Tensor]:
        assert feature_sequence.size(1) == self.num_history_frames, "Input sequence length K does not match."

        offset, mask = self.motion_predictor(feature_sequence, delays_total, delays_per_frame)

        f_delayed = feature_sequence[:, -1]
        f_primary = self.correction_conv(f_delayed, offset, mask)

        if is_training:
            return f_primary, offset, mask
        else:
            return f_primary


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