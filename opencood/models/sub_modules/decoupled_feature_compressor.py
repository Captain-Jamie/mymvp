import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision.ops import deform_conv2d


class HighFrequencyPerception(nn.Module):
    def __init__(self, in_channels):
        super().__init__()
        # 1. 恢复：对微小目标最敏感的拉普拉斯算子 (AP0.7 的功臣)
        laplacian_kernel = torch.tensor([[[-1., -1., -1.],
                                          [-1.,  8., -1.],
                                          [-1., -1., -1.]]])
        self.register_buffer('hp_filter', laplacian_kernel.expand(in_channels, 1, 3, 3))

        # 2. 恢复：极简的 1x1 融合，去掉导致崩盘的 BatchNorm
        self.fuse_conv = nn.Conv2d(in_channels, in_channels, 1)

        # 🌟 3. 新增神技：可学习的缩放调节阀 (LayerScale 思想)
        # 初始化为 0.1，意味着初始只注入 10% 的高频特征。
        # 绝不扰乱原有分类头(AP0.5)，同时给 DCN 保留足够的边缘线索(AP0.7)
        self.alpha = nn.Parameter(torch.ones(1, in_channels, 1, 1) * 0.1)

    def forward(self, x):
        # 提取高频响应
        high_freq = F.conv2d(x, self.hp_filter, padding=1, groups=x.size(1))

        # 生成掩码
        hf_weight = torch.sigmoid(self.fuse_conv(high_freq))

        # 🌟 增强特征：x + (高频信息 * 调节阀 alpha)
        enhanced_x = x + x * hf_weight * self.alpha
        return enhanced_x


class GradientDampingDCN(nn.Module):
    """
    带梯度阻尼的可变形卷积 (DCN)
    作用：提供动态的几何形变能力，精准对齐车辆边缘。
    """

    def __init__(self, in_c, out_c, k=3, p=1, s=1):
        super().__init__()
        # 预测偏移量 offset
        self.offset_conv = nn.Conv2d(in_c, 2 * k * k, k, padding=p, stride=s)

        # 保留 0 初始化，保证初始状态下网络稳定
        nn.init.constant_(self.offset_conv.weight, 0)
        nn.init.constant_(self.offset_conv.bias, 0)

        # 注册 hook 防止梯度爆炸
        self.offset_conv.register_full_backward_hook(self._damping_hook)

        self.conv = nn.Conv2d(in_c, out_c, k, padding=p, stride=s)

    @staticmethod
    def _damping_hook(module, grad_in, grad_out):
        # 阻尼系数 0.1，防止 offset 学习过快导致特征错位
        return tuple([g * 0.1 if g is not None else None for g in grad_in])

    def forward(self, x):
        offset = self.offset_conv(x)
        return deform_conv2d(x, offset, self.conv.weight, self.conv.bias,
                             stride=self.conv.stride, padding=self.conv.padding)


# class GradientDampingDCN(nn.Module):
#     """
#     改进版：带自适应形变缩放的可变形卷积 (DCN)
#     去除了生硬的梯度 hook，采用前向可学习缩放，反向天然实现梯度阻尼。
#     """
#
#     def __init__(self, in_c, out_c, k=3, p=1, s=1):
#         super().__init__()
#         self.offset_conv = nn.Conv2d(in_c, 2 * k * k, k, padding=p, stride=s)
#
#         # 保留 0 初始化，保证初始状态下网络稳定
#         nn.init.constant_(self.offset_conv.weight, 0)
#         nn.init.constant_(self.offset_conv.bias, 0)
#
#         # 🌟 新增：可学习的形变缩放因子 (替代原有的 0.1 硬编码 hook)
#         # 初始化为 0.1，前向形变被抑制，反向传播时梯度天然乘以 0.1
#         # 每个通道拥有独立的缩放权重，能够针对不同特征自适应调节形变与阻尼
#         self.damping_scale = nn.Parameter(torch.ones(1, 2 * k * k, 1, 1) * 0.1)
#
#         self.conv = nn.Conv2d(in_c, out_c, k, padding=p, stride=s)
#
#     def forward(self, x):
#         # 🌟 核心改进：前向计算时引入缩放
#         raw_offset = self.offset_conv(x)
#
#         # 乘以可学习的缩放因子
#         offset = raw_offset * self.damping_scale
#
#         return deform_conv2d(x, offset, self.conv.weight, self.conv.bias,
#                              stride=self.conv.stride, padding=self.conv.padding)


class MRFFE_ContextBlock(nn.Module):
    """
    基于 MRFFE 论文思想设计的轻量化多尺度上下文模块
    作用：用极少的参数量，捕捉从局部到全局的静态上下文信息 (提升 AP0.7)。
    """

    def __init__(self, in_channels):
        super().__init__()
        mid_c = in_channels // 2  # 内部降维以节省参数

        self.reduce_conv = nn.Conv2d(in_channels, mid_c, 1)

        # 分支 1: 局部细节 (标准 3x3)
        self.branch_local = nn.Sequential(
            nn.Conv2d(mid_c, mid_c, 3, padding=1),
            nn.BatchNorm2d(mid_c),
            nn.ReLU()
        )

        # 分支 2: 中距离上下文 (非对称卷积 + 空洞率 3)
        # 使用 1x3 + 3x1 代替 3x3，参数量减少 33%
        self.branch_mid = nn.Sequential(
            nn.Conv2d(mid_c, mid_c, (1, 3), padding=(0, 1)),
            nn.ReLU(),
            nn.Conv2d(mid_c, mid_c, (3, 1), padding=(1, 0)),
            nn.ReLU(),
            nn.Conv2d(mid_c, mid_c, 3, padding=3, dilation=3),  # 空洞卷积
            nn.BatchNorm2d(mid_c),
            nn.ReLU()
        )

        # 分支 3: 远距离/大物体上下文 (非对称卷积 + 空洞率 5)
        # 专门针对大卡车、公交车
        self.branch_far = nn.Sequential(
            nn.Conv2d(mid_c, mid_c, (1, 3), padding=(0, 1)),
            nn.ReLU(),
            nn.Conv2d(mid_c, mid_c, (3, 1), padding=(1, 0)),
            nn.ReLU(),
            nn.Conv2d(mid_c, mid_c, 3, padding=5, dilation=5),  # 更大的空洞卷积
            nn.BatchNorm2d(mid_c),
            nn.ReLU()
        )

        # 融合层
        self.fuse_conv = nn.Conv2d(mid_c * 3, in_channels, 1)

    def forward(self, x):
        x_redu = self.reduce_conv(x)

        f1 = self.branch_local(x_redu)
        f2 = self.branch_mid(x_redu)
        f3 = self.branch_far(x_redu)

        # 拼接多尺度特征
        f_cat = torch.cat([f1, f2, f3], dim=1)
        return self.fuse_conv(f_cat)


class SpatialPayloadRefiner(nn.Module):
    """
    终极版几何流：动态 DCN + 静态 MRFFE + 全局抗噪 GAP
    """

    def __init__(self, in_channels, reduction=2):
        super().__init__()
        mid_c = in_channels // reduction

        # 预处理降维
        self.pre = nn.Sequential(nn.Conv2d(in_channels, mid_c, 1), nn.ReLU())

        # Path 1: 动态分支 (DCN) - 负责精细的微小形变
        self.branch_dia = nn.Sequential(
            GradientDampingDCN(mid_c, mid_c),
            nn.BatchNorm2d(mid_c),
            nn.ReLU()
        )

        # Path 2: 静态多尺度分支 (MRFFE) - 负责大物体对齐
        self.branch_ctx = MRFFE_ContextBlock(mid_c)

        # Path 3: 全局抗噪分支 (GAP) - 负责抑制背景误检 (保 AP0.5)
        self.branch_global = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),  # 压缩成 1x1 全局指纹
            nn.Conv2d(mid_c, mid_c, 1),  # 通道交互
            nn.Sigmoid()  # 生成全局门控权重
        )

        # SKNet 风格的动态融合模块
        self.gap = nn.AdaptiveAvgPool2d(1)
        self.fc = nn.Sequential(
            nn.Conv2d(mid_c, mid_c // 4, 1),
            nn.ReLU(),
            nn.Conv2d(mid_c // 4, 2 * mid_c, 1)
        )

        # 恢复通道数 (注意：这里不要加 0 初始化，依赖外层 project_conv 的近零初始化)
        self.recover_conv = nn.Conv2d(mid_c, in_channels, 1)

    def forward(self, x):
        x_redu = self.pre(x)

        # 1. 计算动态特征 (DCN)
        f_dia = self.branch_dia(x_redu)

        # 2. 计算静态上下文 (MRFFE)
        f_ctx_raw = self.branch_ctx(x_redu)

        # 3. 应用全局抗噪 (Global Gating)
        # 用全局信息去过滤静态特征中的背景噪声
        global_gate = self.branch_global(x_redu)
        f_ctx = f_ctx_raw * global_gate + f_ctx_raw  # 增强+残差

        # 4. SKNet 融合: 决定“多听 DCN 的”还是“多听 MRFFE 的”
        U = f_dia + f_ctx
        b, c, h, w = x_redu.shape

        attn = self.fc(self.gap(U))
        attn = attn.view(b, 2, -1, 1, 1)
        attn = attn.softmax(dim=1)

        # 加权融合
        f_fused = f_dia * attn[:, 0] + f_ctx * attn[:, 1]

        refined_feat = self.recover_conv(f_fused)
        return refined_feat


class TransmissionMaskController(nn.Module):
    def __init__(self, in_channels):
        super().__init__()
        self.bg_pool = nn.AvgPool2d(kernel_size=15, stride=1, padding=7)
        self.hyper_net = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(in_channels, in_channels // 4, 1),
            nn.ReLU(),
            nn.Conv2d(in_channels // 4, in_channels, 1),
            nn.Sigmoid()
        )
        nn.init.constant_(self.hyper_net[-2].bias, -2.0)
        self.logit_conv = nn.Conv2d(in_channels, 1, 1)
        # 定义一个可学习的缩放参数，初始值设为 0.5
        self.thresh_scale = nn.Parameter(torch.tensor(0.5))

    def forward(self, x):
        # print("objobjobjobj")
        background = self.bg_pool(x)
        saliency = torch.abs(x - background)
        thresh = self.hyper_net(x) * torch.abs(self.thresh_scale)
        refined_saliency = torch.relu(saliency - thresh)
        mask_logits = self.logit_conv(refined_saliency)
        return mask_logits


class DecoupledFeatureCompressor(nn.Module):
    def __init__(self, in_channels=256):
        super().__init__()
        # 新增高频感知模块
        self.hfp_module = HighFrequencyPerception(in_channels)

        self.transmission_mask_controller = TransmissionMaskController(in_channels)
        self.spatial_payload_refiner = SpatialPayloadRefiner(in_channels)
        self.project_conv = nn.Conv2d(in_channels, in_channels, 1)
        # 近零初始化保持不变
        nn.init.normal_(self.project_conv.weight, mean=0.0, std=0.001)
        nn.init.constant_(self.project_conv.bias, 0)

    def forward(self, x):
        # 1. 前景掩码 Logits
        mask_logits = self.transmission_mask_controller(x)

        # ==========================================
        # 🌟 2. 高频感知增强 (HS-FPN 思想) 🌟
        # ==========================================
        # 过滤掉低频背景，突出微小目标的边缘高频信息
        x_sharpened = self.hfp_module(x)

        # 3. 处理锐化后的特征
        # 此时 DCN 看到的远处车辆轮廓将非常清晰
        refined_payload_delta = self.spatial_payload_refiner(x_sharpened)
        delta = self.project_conv(refined_payload_delta)

        # 4. 融合 (外层依然会用 Top-K Mask 进行压缩)
        refined_feat = x + delta

        return refined_feat, mask_logits