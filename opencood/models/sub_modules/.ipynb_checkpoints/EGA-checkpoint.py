import torch
import torch.nn as nn
import torch.nn.functional as F
import math


class Conv_Extra(nn.Module):
    """卷积增强模块（轻量化版本）"""

    def __init__(self, in_channels):
        super(Conv_Extra, self).__init__()
        # 瓶颈结构：降维 -> 深度可分离卷积 -> 恢复维度（中间通道数减半）
        self.conv1 = nn.Conv2d(in_channels, 32, kernel_size=1)  # 原64→32
        self.bn1 = nn.BatchNorm2d(32)
        self.relu1 = nn.ReLU(inplace=False)  # 关闭inplace

        # 深度可分离卷积替代普通3x3卷积
        self.depth_conv = nn.Conv2d(32, 32, 3, padding=1, groups=32)  # 分组卷积降低参数量
        self.point_conv = nn.Conv2d(32, 32, 1)  # 点卷积调整通道
        self.bn2 = nn.BatchNorm2d(32)
        self.relu2 = nn.ReLU(inplace=False)  # 关闭inplace

        self.conv3 = nn.Conv2d(32, in_channels, kernel_size=1)
        self.bn3 = nn.BatchNorm2d(in_channels)

    def forward(self, x):
        identity = x
        out = self.conv1(x)
        out = self.bn1(out)
        out = self.relu1(out)

        out = self.depth_conv(out)
        out = self.point_conv(out)
        out = self.bn2(out)
        out = self.relu2(out)

        out = self.conv3(out)
        out = self.bn3(out)

        out = out + identity  # 非原地加法
        return out


class AttentionModule(nn.Module):
    """边缘注意力模块（轻量化版本）"""

    def __init__(self, in_channels):
        super(AttentionModule, self).__init__()
        # 边缘检测通道数减半（原in_channels→in_channels//2）
        self.edge_detect = nn.Sequential(
            nn.Conv2d(in_channels, in_channels//2, 3, padding=1),
            nn.BatchNorm2d(in_channels//2),
            nn.ReLU(inplace=True)
        )

        # 通道注意力中间层减半（原//8→//16）
        self.channel_attention = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(in_channels, max(in_channels//16, 1), 1),  # 减少中间通道
            nn.ReLU(inplace=True),
            nn.Conv2d(max(in_channels//16, 1), in_channels, 1),
            nn.Sigmoid()
        )

        # 空间注意力改用1x1卷积（原3x3→1x1）
        self.spatial_attention = nn.Sequential(
            nn.Conv2d(2, 1, 1),  # 输入为max+mean的2通道
            nn.Sigmoid()
        )

        # 融合层输入通道减少（原in_channels+2→in_channels//2+2）
        self.fusion = nn.Sequential(
            nn.Conv2d((in_channels//2)+2, in_channels//2, 1),  # 降维减少计算
            nn.BatchNorm2d(in_channels//2),
            nn.ReLU(inplace=True),
            nn.Conv2d(in_channels//2, 1, 1),  # 输出1通道注意力图
            nn.Sigmoid()
        )

        # 注册Sobel核作为缓冲区（关键修复：补充遗漏的注册代码）
        self.register_buffer('sobel_x',
            torch.tensor([[-1., 0., 1.], [-2., 0., 2.], [-1., 0., 1.]]).view(1, 1, 3, 3))
        self.register_buffer('sobel_y',
            torch.tensor([[-1., -2., -1.], [0., 0., 0.], [1., 2., 1.]]).view(1, 1, 3, 3))

    def forward(self, x):
        edge_feat = self.edge_detect(x)  # 输出通道减半
        channel_attn = self.channel_attention(x) * x  # 通道注意力

        # 空间注意力简化计算
        max_mean = torch.cat([x.max(1, keepdim=True)[0], x.mean(1, keepdim=True)], 1)
        spatial_attn = self.spatial_attention(max_mean)

        # Sobel边缘检测（使用注册的缓冲区）
        grad_x = F.conv2d(x.mean(1, keepdim=True), self.sobel_x, padding=1)  # 现在能正确访问sobel_x
        grad_y = F.conv2d(x.mean(1, keepdim=True), self.sobel_y, padding=1)
        edge_map = torch.sqrt(grad_x**2 + grad_y**2)

        # 融合特征（通道数减少）
        fused_feat = torch.cat([edge_feat, edge_map, spatial_attn], 1)
        return self.fusion(fused_feat)


class AttentionGuidedEdgeGaussianAggregation(nn.Module):
    """注意力引导的边缘高斯聚合模块"""

    def __init__(self, in_channels=None, kernel_size=5, sigma=1.0, feature_extra=True):
        super(AttentionGuidedEdgeGaussianAggregation, self).__init__()
        self.kernel_size = kernel_size
        self.sigma = sigma
        self.feature_extra = feature_extra
        self.in_channels = in_channels

        # 注意力模块和特征增强模块将在第一次前向传播时初始化
        self.attention_module = None
        self.feature_enhancement = None
        self.fusion_layer = None

        # 预计算高斯核
        self.register_buffer('gaussian_filter', self._gaussian_kernel(kernel_size, sigma))

    def _init_layers(self, in_channels):
        """根据输入特征的通道数初始化层"""
        self.in_channels = in_channels

        # 创建模块并确保它们在与输入相同的设备上
        self.attention_module = AttentionModule(in_channels)

        if self.feature_extra:
            self.feature_enhancement = Conv_Extra(in_channels)

        self.fusion_layer = nn.Sequential(
            nn.Conv2d(in_channels * 2, in_channels, kernel_size=1, stride=1, padding=0),
            nn.BatchNorm2d(in_channels),
            nn.ReLU(inplace=True)
        )

    def _gaussian_kernel(self, kernel_size, sigma):
        """生成2D高斯核"""
        # 创建坐标网格
        x_cord = torch.arange(kernel_size)
        x_grid = x_cord.repeat(kernel_size).view(kernel_size, kernel_size)
        y_grid = x_grid.t()
        xy_grid = torch.stack([x_grid, y_grid], dim=-1).float()

        # 计算中心位置
        mean = (kernel_size - 1) / 2.
        # 计算2D高斯核
        variance = sigma ** 2
        gaussian_kernel = torch.exp(
            -torch.sum((xy_grid - mean) ** 2., dim=-1) / (2 * variance)
        )
        # 归一化
        gaussian_kernel = gaussian_kernel / torch.sum(gaussian_kernel)

        # 调整形状适用于卷积操作 [1, 1, kernel_size, kernel_size]
        gaussian_kernel = gaussian_kernel.view(1, 1, kernel_size, kernel_size)

        return gaussian_kernel

    def apply_gaussian_filter(self, x):
        """应用高斯滤波"""
        # 扩展高斯核到所有通道并确保在正确的设备上
        extended_filter = self.gaussian_filter.expand(x.size(1), 1, self.kernel_size, self.kernel_size)
        # 应用滤波
        padding = (self.kernel_size - 1) // 2
        return F.conv2d(x, extended_filter, padding=padding, groups=x.size(1))

    def forward(self, x):
        """前向传播"""
        # 第一次调用时初始化层
        if self.attention_module is None:
            self._init_layers(x.size(1))
            # 确保所有模块都在与输入相同的设备上
            self.to(x.device)

        # 生成注意力图
        attention_mask = self.attention_module(x)

        # 应用高斯滤波
        filtered_features = self.apply_gaussian_filter(x)

        # 注意力引导的特征混合
        # 边缘区域 (高注意力) 保留原始细节，非边缘区域应用高斯滤波
        enhanced_features = x * attention_mask + filtered_features * (1 - attention_mask)

        # 如果启用了特征增强，应用额外的卷积处理
        if self.feature_extra and self.feature_enhancement is not None:
            enhanced_features = self.feature_enhancement(enhanced_features)

        # 将原始特征与增强后的特征拼接，然后融合
        fused_features = self.fusion_layer(torch.cat([x, enhanced_features], dim=1))

        return fused_features


class AGEGA_Block(nn.Module):
    """多尺度聚合块（轻量化版本）"""

    def __init__(self, in_channels=None, kernel_sizes=[3,5], sigmas=[0.8,1.2], feature_extra=True):
        super().__init__()
        self.in_channels = in_channels
        self.kernel_sizes = kernel_sizes  # 改用更小的kernel_size
        self.sigmas = sigmas
        self.feature_extra = feature_extra
        self.edge_enhancers = None
        self.fusion_weights = None  # 新增可学习权重

    def _init_layers(self, in_channels):
        # 创建增强器（使用轻量化后的模块）
        self.edge_enhancers = nn.ModuleList([
            AttentionGuidedEdgeGaussianAggregation(in_channels, ks, s, False)
            for ks, s in zip(self.kernel_sizes, self.sigmas)
        ])
        # 可学习的融合权重（初始化为0.5）
        self.fusion_weights = nn.Parameter(torch.ones(len(self.kernel_sizes)) * 0.5)
        # 可选增强（使用轻量化Conv_Extra）
        self.extra = Conv_Extra(in_channels) if self.feature_extra else None

    def forward(self, x):
        if self.edge_enhancers is None:
            self._init_layers(x.size(1))
            self.to(x.device)

        # 加权融合替代拼接（避免通道数倍增）
        enhanced = [e(x) for e in self.edge_enhancers]
        fused = x  # 原始特征
        for i, e in enumerate(enhanced):
            fused = fused + self.fusion_weights[i] * e  # 非原地加法
        return self.extra(fused) if self.extra else fused