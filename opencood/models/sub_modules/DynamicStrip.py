import torch
import torch.nn as nn


class DynamicStripConv(nn.Module):
    def __init__(self, dim, k1, k2, ratio=4):
        super().__init__()

        k1 = k1 if k1 % 2 else k1 + 1
        k2 = k2 if k2 % 2 else k2 + 1
        mid_k = (k1 + k2) // 2
        mid_k = mid_k if mid_k % 2 else mid_k + 1

        # 动态卷积参数生成
        self.dynamic = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(dim, dim // ratio, 1),
            nn.ReLU(),
            nn.Conv2d(dim // ratio, 3 * dim, 1),
            nn.Sigmoid()
        )

        # 多尺度条带卷积
        self.conv_layers = nn.ModuleList([
            nn.Conv2d(dim, dim, (k, 1), padding=(k // 2, 0), groups=dim)
            for k in [k1, k2, mid_k]
        ])

        # 跨通道交互
        self.channel_mixer = nn.Conv2d(dim * 3, dim, 1, groups=4)

    def forward(self, x):
        # 动态权重生成
        B, C, H, W = x.shape
        weights = self.dynamic(x).reshape(B, 3, C, 1, 1)  # 调整为 [B, 3, C, 1, 1]

        # 多尺度特征提取
        features = [conv(x) for conv in self.conv_layers]
        # 扩展权重到特征图尺寸
        weighted_features = sum([w.expand(B, -1, -1, H, W) * f.unsqueeze(1) for w, f in zip(weights, features)])

        # 通道交互
        return self.channel_mixer(weighted_features.view(B, 3 * C, H, W)) * x

class DynamicStripModule(nn.Module):
    def __init__(self, d_model, k1, k2):
        super().__init__()

        self.proj_1 = nn.Conv2d(d_model, d_model, 1)
        self.activation = nn.GELU()
        self.spatial_gating_unit = DynamicStripConv(d_model, k1, k2)
        self.proj_2 = nn.Conv2d(d_model, d_model, 1)

    def forward(self, x):
        # print("DS DS DS DS DS DS DS DS")
        shorcut = x.clone()
        x = self.proj_1(x)
        x = self.activation(x)
        x = self.spatial_gating_unit(x)
        x = self.proj_2(x)
        x = x + shorcut
        return x

if __name__ == "__main__":
    # 模块参数
    batch_size = 3
    channels = 384
    height = 96
    width = 352

    dsm = DynamicStripModule(d_model=channels, k1=3, k2=9)
    print(dsm)

    # 生成随机输入张量 (batch_size, channels, height, width)
    x = torch.randn(batch_size, channels, height, width)

    # 打印输入张量的形状
    print("Input shape:", x.shape)

    # 前向传播计算输出
    output = dsm(x)

    # 打印输出张量的形状
    print("Output shape:", output.shape)