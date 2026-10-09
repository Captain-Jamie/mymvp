import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision.ops import deform_conv2d


# =====================================================================
# 几何流
# =====================================================================
class GradientDampingDCN(nn.Module):
    def __init__(self, in_c, out_c, k=3, p=1, s=1):
        super().__init__()
        self.offset_conv = nn.Conv2d(in_c, 2 * k * k, k, padding=p, stride=s)
        self.offset_conv.register_full_backward_hook(self._damping_hook)
        self.conv = nn.Conv2d(in_c, out_c, k, padding=p, stride=s)
        nn.init.constant_(self.offset_conv.weight, 0)
        nn.init.constant_(self.offset_conv.bias, 0)

    @staticmethod
    def _damping_hook(module, grad_in, grad_out):
        return tuple([g * 0.1 if g is not None else None for g in grad_in])

    def forward(self, x):
        offset = self.offset_conv(x)
        return deform_conv2d(x, offset, self.conv.weight, self.conv.bias, stride=1, padding=1)


class GeometryStream(nn.Module):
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
        self.final_conv = nn.Conv2d(mid_c, 1, 1)

    def forward(self, x):
        x_redu = self.pre(x)
        f_dia = self.branch_dia(x_redu)
        f_ctx = self.branch_ctx(x_redu)

        # SK Fusion (特征层面)
        U = f_dia + f_ctx
        attn = self.fc(self.gap(U)).softmax(dim=1).view(x.shape[0], 2, -1, 1, 1)
        f_fused = f_dia * attn[:, 0] + f_ctx * attn[:, 1]

        # 1. 生成增强后的几何特征 (Feature)
        refined_feat = self.recover_conv(f_fused)

        # 2. 生成 Mask Logits
        logits = self.final_conv(f_fused)

        return refined_feat, logits

# =====================================================================
# 对象流
# =====================================================================
class ObjectStream(nn.Module):
    def __init__(self, in_channels):
        super().__init__()

        # 1. 局部背景估计 (Local Background Estimation)
        # 使用 15x15 的大核进行平滑，提取局部低频背景
        self.bg_pool = nn.AvgPool2d(kernel_size=15, stride=1, padding=7)

        # 2. 超网络 (HyperNet) 用于预测动态阈值
        self.hyper_net = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(in_channels, in_channels // 4, 1),
            nn.ReLU(),
            nn.Conv2d(in_channels // 4, in_channels, 1),
            nn.Sigmoid()
        )

        # 【关键修复】初始化偏置为 -2.0
        # Sigmoid(-2.0) ≈ 0.12，确保初始阈值较小，让梯度能流进来
        nn.init.constant_(self.hyper_net[-2].bias, -2.0)

        # 3. 最终映射
        self.final_conv = nn.Conv2d(in_channels, 1, 1)

        # 特征加权层 (可选，为了让特征数值更稳定)
        self.feat_scale = nn.Parameter(torch.ones(1, in_channels, 1, 1))

    def forward(self, x):
        # x: [B, C, H, W]

        # Step A: 估计局部背景
        # 假设背景是缓慢变化的低频信号
        background = self.bg_pool(x)

        # Step B: 计算显著性残差 (Saliency Residual)
        # 【关键修复】使用绝对值！我们只关心"差异"，不关心正负
        # 这样避免了负值特征与几何流的正值特征互相抵消
        saliency = torch.abs(x - background)

        # Step C: 预测动态阈值
        # 限制阈值最大不超过特征幅值的 50%，防止全杀
        thresh = self.hyper_net(x) * 0.5

        # Step D: 软阈值去噪 (Soft Thresholding)
        # 公式: ReLU(|x-bg| - lambda)
        # 这步操作后，背景噪声会被置为 0 (稀疏化)
        refined_foreground = torch.relu(saliency - thresh)

        # 1. 返回去噪后的前景特征 (Feature)
        # 这里的 refined_foreground 已经是纯净的车辆特征了
        refined_feat = refined_foreground * self.feat_scale

        # 2. 生成 Mask Logits
        logits = self.final_conv(refined_foreground)

        return refined_feat, logits


class MultiscaleAdaptiveFusion(nn.Module):
    """
    多尺度自适应融合模块 (Inspired by MGAM)
    替代简单的 1x1 卷积。
    功能：
    1. 使用多尺度池化 (MFEM) 捕获“车辆(小)”和“道路(大)”的上下文。
    2. 使用通道注意力机制动态加权。
    """

    def __init__(self, in_channels, out_channels):
        super().__init__()

        # 1. 降维/特征整合层 (基础融合)
        self.main_conv = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, 1),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True)
        )

        # 2. MFEM 风格的多尺度分支 (无参数，纯上下文)
        # 3x3 对应车辆附近的局部环境
        # 5x5 对应更宽阔的道路结构
        self.pool3 = nn.AvgPool2d(kernel_size=3, stride=1, padding=1)
        self.pool5 = nn.AvgPool2d(kernel_size=5, stride=1, padding=2)

        # 3. 融合权重的生成器 (轻量级 SE-Like 结构)
        # 输入是 3 倍通道 (原始 + pool3 + pool5)
        # 输出是 3 个权重向量
        self.fusion_weights = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(out_channels * 3, out_channels // 2, 1),
            nn.ReLU(),
            nn.Conv2d(out_channels // 2, 3, 1),  # 输出 3 个标量权重
            nn.Softmax(dim=1)  # 保证权重之和为 1
        )

        # 最终的平滑层
        self.final_smooth = nn.Conv2d(out_channels, out_channels, 1)

    def forward(self, x):
        # x: [B, 2*C, H, W] (拼接后的 Geo + Obj)

        # Step 1: 基础融合与降维 -> [B, C, H, W]
        base_feat = self.main_conv(x)

        # Step 2: 多尺度上下文提取 (MFEM 思想)
        # [cite: 2786] 使用 AvgPool 提取多尺度特征，不增加参数
        feat_k3 = self.pool3(base_feat)
        feat_k5 = self.pool5(base_feat)

        # Step 3: 计算动态融合权重
        # 拼接三个尺度的特征用于判断重要性
        # stacks: [B, 3*C, H, W] -> GlobalPool -> MLP -> Weights
        stacks = torch.cat([base_feat, feat_k3, feat_k5], dim=1)
        weights = self.fusion_weights(stacks)  # [B, 3, 1, 1]

        w0 = weights[:, 0:1, :, :]
        w1 = weights[:, 1:2, :, :]
        w2 = weights[:, 2:3, :, :]

        # Step 4: 加权融合
        fused = w0 * base_feat + w1 * feat_k3 + w2 * feat_k5

        return self.final_smooth(fused)


# =====================================================================
# 4. [修复版] 总控模块
# =====================================================================
class HierarchicalROIGenerator(nn.Module):
    def __init__(self, in_channels, config={}):
        super().__init__()
        self.use_geo = config.get('use_geometry_stream', True)
        self.use_obj = config.get('use_object_stream', True)

        if self.use_geo: self.geo_stream = GeometryStream(in_channels)
        if self.use_obj: self.obj_stream = ObjectStream(in_channels)

        # === [关键改进] 学习型融合层 ===
        # 如果双流都开，输入通道是 2 * in_channels，输出是 in_channels
        if self.use_geo and self.use_obj:
            self.fusion_module = MultiscaleAdaptiveFusion(in_channels * 2, in_channels)

        # 自监督头 (保持不变)
        self.recon_head = nn.Sequential(
            nn.Conv2d(in_channels, in_channels // 2, 1),
            nn.ReLU(),
            nn.Conv2d(in_channels // 2, 1, 1)
        )

    def forward(self, x):
        B, C, H, W = x.shape

        # 1. 获取特征和 Mask
        if self.use_geo:
            feat_geo, logits_geo = self.geo_stream(x)
            mask_geo = torch.sigmoid(logits_geo)
        else:
            feat_geo = torch.zeros_like(x)
            mask_geo = torch.zeros((B, 1, H, W), device=x.device)

        if self.use_obj:
            feat_obj, logits_obj = self.obj_stream(x)
            mask_obj = torch.sigmoid(logits_obj)
        else:
            feat_obj = torch.zeros_like(x)
            mask_obj = torch.zeros((B, 1, H, W), device=x.device)

        # === 2. [核心修复] 融合逻辑 ===
        if self.use_obj and self.use_geo:
            # 1. 拼接
            cat_feat = torch.cat([feat_geo, feat_obj], dim=1)

            # 2. 多尺度融合 (替代原来的 self.fusion_conv)
            final_feat = self.fusion_module(cat_feat)

            # 3. Mask 取最大值
            final_mask = torch.max(mask_geo, mask_obj)

        elif self.use_geo:
            final_feat = feat_geo
            final_mask = mask_geo
        elif self.use_obj:
            final_feat = feat_obj
            final_mask = mask_obj
        else:
            final_feat = x
            final_mask = torch.ones_like(mask_geo)

        # 3. 自监督 Loss (保持不变)
        aux_loss = 0
        if self.training:
            with torch.no_grad():
                energy_target = torch.mean(torch.abs(x), dim=1, keepdim=True)
                energy_target = (energy_target - energy_target.min()) / (
                            energy_target.max() - energy_target.min() + 1e-6)

            recon_pred = self.recon_head(final_feat)
            recon_loss = F.mse_loss(torch.sigmoid(recon_pred), energy_target)
            sparsity_loss = torch.mean(final_mask)
            aux_loss = 1.0 * recon_loss + 0.001 * sparsity_loss

        return final_feat, final_mask, aux_loss