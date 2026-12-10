import torch
import torch.nn as nn


class EfficientLocalizationAttention(nn.Module):
    def __init__(self, channel, kernel_size=(5, 9)):  # 调整为不同方向不同kernel
        super().__init__()
        # 高度方向kernel（48维度）
        self.kernel_h = kernel_size[0]
        self.pad_h = self.kernel_h // 2

        # 宽度方向kernel（176维度）
        self.kernel_w = kernel_size[1]
        self.pad_w = self.kernel_w // 2

        # 分离高度和宽度的卷积层
        self.conv_h = nn.Conv1d(channel, channel,
                                kernel_size=self.kernel_h,
                                padding=self.pad_h,
                                groups=channel,
                                bias=False)

        self.conv_w = nn.Conv1d(channel, channel,
                                kernel_size=self.kernel_w,
                                padding=self.pad_w,
                                groups=channel,
                                bias=False)

        self.gn = nn.GroupNorm(16, channel)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        # print("ELA ELA ELA ELA ELA ELA ELA ")
        b, c, h, w = x.size()

        # 处理高度维度
        x_h = torch.mean(x, dim=3, keepdim=True).view(b, c, h)
        x_h = self.sigmoid(self.gn(self.conv_h(x_h))).view(b, c, h, 1)

        # 处理宽度维度
        x_w = torch.mean(x, dim=2, keepdim=True).view(b, c, w)
        x_w = self.sigmoid(self.gn(self.conv_w(x_w))).view(b, c, 1, w)

        # 在两个维度上应用注意力
        return x * x_h * x_w


# 示例用法 ELABase(ELA-B)
if __name__ == "__main__":
    # 创建一个形状为 [batch_size, channels, height, width]输入张量
    input = torch.randn(4, 384, 96, 352)
    print(f"输入形状: {input.shape}")
    # 初始化模块
    ela = EfficientLocalizationAttention(channel=384, kernel_size=(5, 9))
    # 前向传播
    output = ela(input)
    # 打印出输出张量的形状，它将与输入形状相匹配
    print(f"输出形状: {output.shape}")