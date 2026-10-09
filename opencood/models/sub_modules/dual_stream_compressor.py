import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision.ops import deform_conv2d


class GradientDampingDCN(nn.Module):
    """
    带梯度阻尼的 DCN (保持不变)
    """

    def __init__(self, in_c, out_c, k=3, p=1, s=1):
        super().__init__()
        self.offset_conv = nn.Conv2d(in_c, 2 * k * k, k, padding=p, stride=s)
        nn.init.constant_(self.offset_conv.weight, 0)
        nn.init.constant_(self.offset_conv.bias, 0)
        self.offset_conv.register_full_backward_hook(self._damping_hook)
        self.conv = nn.Conv2d(in_c, out_c, k, padding=p, stride=s)

    @staticmethod
    def _damping_hook(module, grad_in, grad_out):
        return tuple([g * 0.1 if g is not None else None for g in grad_in])

    def forward(self, x):
        offset = self.offset_conv(x)
        return deform_conv2d(x, offset, self.conv.weight, self.conv.bias, stride=1, padding=1)


class GeometryStream(nn.Module):
    """
    背景/几何流 (保持不变)
    """

    def __init__(self, in_channels, reduction=2):
        super().__init__()
        mid_c = in_channels // reduction
        self.pre = nn.Sequential(nn.Conv2d(in_channels, mid_c, 1), nn.ReLU())
        self.branch_dia = nn.Sequential(GradientDampingDCN(mid_c, mid_c), nn.BatchNorm2d(mid_c), nn.ReLU())
        self.branch_ctx = nn.Sequential(nn.Conv2d(mid_c, mid_c, 3, padding=2, dilation=2), nn.BatchNorm2d(mid_c),
                                        nn.ReLU())

        self.gap = nn.AdaptiveAvgPool2d(1)
        self.fc = nn.Sequential(nn.Conv2d(mid_c, mid_c // 4, 1), nn.ReLU(), nn.Conv2d(mid_c // 4, 2 * mid_c, 1))

        self.recover_conv = nn.Conv2d(mid_c, in_channels, 1)
        # 初始化 recover_conv 为接近 0，保证初始状态对主干影响极小
        nn.init.constant_(self.recover_conv.weight, 0)
        nn.init.constant_(self.recover_conv.bias, 0)

    def forward(self, x):
        x_redu = self.pre(x)
        f_dia = self.branch_dia(x_redu)
        f_ctx = self.branch_ctx(x_redu)
        U = f_dia + f_ctx
        attn = self.fc(self.gap(U)).softmax(dim=1).view(x.shape[0], 2, -1, 1, 1)
        f_fused = f_dia * attn[:, 0] + f_ctx * attn[:, 1]
        refined_feat = self.recover_conv(f_fused)
        return refined_feat


class ObjectStream(nn.Module):
    """
    前景流：只负责生成 Mask，不再破坏特征
    """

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

        # 这里的卷积输入是 Difference，输出是 Logits
        self.logit_conv = nn.Conv2d(in_channels, 1, 1)

    def forward(self, x):
        # 1. 计算显著性 (仅用于生成 Mask)
        background = self.bg_pool(x)
        saliency = torch.abs(x - background)

        # 2. 软阈值去噪 (仅影响 Mask 的生成)
        thresh = self.hyper_net(x) * 0.5
        # 我们希望 Mask 关注那些显著性大于阈值的地方
        # 这里不输出特征，只输出 logits
        # 使用 saliency - thresh 作为 logits 的输入依据

        refined_saliency = torch.relu(saliency - thresh)

        # 生成 Mask Logits
        mask_logits = self.logit_conv(refined_saliency)

        return mask_logits


class GuidedDualCompressor(nn.Module):
    """
    修正版：零干扰残差增强器
    目标：确保初始状态下 output == input，完全不影响 Baseline 性能
    """
    def __init__(self, in_channels=256):
        super().__init__()
        
        self.geo_stream = GeometryStream(in_channels)
        self.obj_stream = ObjectStream(in_channels)
        
        # 融合门控：决定在哪里注入背景信息
        self.gate_conv = nn.Sequential(
            nn.Conv2d(in_channels * 2, in_channels, 1),
            nn.Sigmoid()
        )
        
        # --- 关键修改 ---
        # 移除 BN 和 ReLU，只使用一个 1x1 卷积做线性映射
        # 这样可以保证我们添加的只是一个纯粹的“增量 delta”
        self.project_conv = nn.Conv2d(in_channels, in_channels, 1)
        
        # --- 严格的零初始化 ---
        # 确保 training step 0 时，enhanced_delta 全为 0
        # 从而保证 final_feat 严格等于 x
        nn.init.constant_(self.project_conv.weight, 0)
        nn.init.constant_(self.project_conv.bias, 0)

    def forward(self, x):
        """
        x: [B, C, H, W]
        """
        # 1. 掩码生成 (只用于后续 Top-K，不影响特征)
        mask_logits = self.obj_stream(x)
        
        # 2. 几何流特征提取
        geo_feat = self.geo_stream(x)
        
        # 3. 门控计算
        # 拼接原始特征和几何特征，计算融合系数 gate (0~1)
        concat_feat = torch.cat([x, geo_feat], dim=1)
        gate = self.gate_conv(concat_feat)
        
        # 4. 计算增量
        # 我们只把 gate 作用在 geo_feat 上
        feature_to_add = gate * geo_feat
        
        # 通过全零初始化的卷积层
        delta = self.project_conv(feature_to_add)
        
        # 5. 纯线性残差连接
        # 没有任何 BN 或 ReLU 干扰原始 x 的分布
        final_feat = x + delta
        
        return final_feat, mask_logits

# class GuidedDualCompressor(nn.Module):
#     """
#     修改后的主类：残差增强模式
#     """

#     def __init__(self, in_channels=256):
#         super().__init__()

#         self.geo_stream = GeometryStream(in_channels)
#         self.obj_stream = ObjectStream(in_channels)

#         # 融合门控
#         self.gate_conv = nn.Sequential(
#             nn.Conv2d(in_channels * 2, in_channels, 1),
#             nn.Sigmoid()
#         )

#         # 最终整合层 (初始化为 Identity 或者是微小的残差)
#         self.residual_conv = nn.Sequential(
#             nn.Conv2d(in_channels, in_channels, 3, padding=1),
#             nn.BatchNorm2d(in_channels),
#             nn.ReLU()
#         )
#         # 初始化最后一个 BN 的 weight 为 0，确保初始输出 = 输入
#         # 这对于 ResNet 结构非常重要
#         nn.init.constant_(self.residual_conv[1].weight, 0)

#     def forward(self, x):
#         """
#         x: [B, C, H, W] 原始特征
#         """
#         # 1. 掩码生成 (只决定传哪里)
#         mask_logits = self.obj_stream(x)

#         # 2. 特征增强 (Geometry 提供上下文)
#         geo_feat = self.geo_stream(x)

#         # 3. 残差融合
#         # 逻辑：Feature = Input + Gate * Geometry
#         # 我们不再使用 obj_stream 输出的特征，因为它丢失了太多信息
#         # 我们直接使用原始 x 作为基础

#         # 计算门控 (根据 x 和 geo 决定融合程度)
#         concat_feat = torch.cat([x, geo_feat], dim=1)
#         gate = self.gate_conv(concat_feat)

#         # 增强特征
#         enhancement = gate * geo_feat

#         # 残差连接：这是性能不掉点的关键！
#         # final_feat = x + Conv(enhancement)
#         final_feat = x + self.residual_conv(enhancement)

#         return final_feat, mask_logits