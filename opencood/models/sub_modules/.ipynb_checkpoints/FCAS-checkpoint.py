import torch
from torch import nn
from torchvision.ops import DeformConv2d


class FeatureCalibrationAndSparsification(nn.Module):
    def __init__(self, dim=256):
        super().__init__()
        self.dim = dim

        # 特征校准模块
        # 偏移量卷积
        self.offset_conv = nn.Conv2d(dim, 18, kernel_size=3, padding=1)
        self.calibration = nn.Sequential(
            DeformConv2d(dim, dim, kernel_size=3, padding=1),
            nn.BatchNorm2d(dim),
            nn.ReLU()
        )

        # 特征稀疏化模块
        self.sparse_attention = nn.Sequential(
            nn.Conv2d(dim, dim // 4, 1),
            nn.GELU(),
            nn.Conv2d(dim // 4, dim, 1)
        )

        # 特征空间校准组件
        self.feature_spatial_calibration = nn.Sequential(
            nn.Conv2d(dim, dim, kernel_size=1),
            nn.BatchNorm2d(dim),
            nn.ReLU()
        )
        self.spatial_attention = nn.Conv2d(dim, 1, kernel_size=7, padding=3)


    def forward(self, x):
#         # 特征校准
#         # 计算偏移量
#         offset = self.offset_conv(x)
#         # 提取 DeformConv2d 层
#         deform_conv = self.calibration[0]
#         # 手动调用 DeformConv2d 层并传入偏移量
#         calibrated = deform_conv(x, offset)
#         # 继续执行后续的 BatchNorm 和 ReLU 操作
#         for module in self.calibration[1:]:
#             calibrated = module(calibrated)

#         # 特征空间校准
#         calibrated = self.feature_spatial_calibration(calibrated)
#         attn = self.spatial_attention(calibrated)
#         attn = torch.sigmoid(attn)
#         calibrated = calibrated * attn

        # 特征稀疏化
        calibrated = x
        sparse_logits = self.sparse_attention(calibrated)
        mean_abs = torch.mean(torch.abs(sparse_logits))
        sparse_weights = torch.sigmoid(sparse_logits / mean_abs)
        sparsified = calibrated * sparse_weights

        return sparsified


# 测试
if __name__ == "__main__":
    # 输入数据维度
    batch_size = 2
    channels = 256
    height = 48
    width = 176

    # 创建模块实例
    fcs_module = FeatureCalibrationAndSparsification(dim=channels)

    # 生成随机输入张量
    x = torch.randn(batch_size, channels, height, width)

    # 前向传播
    output = fcs_module(x)

    # 打印输出张量的形状
    print("Output shape:", output.shape)
