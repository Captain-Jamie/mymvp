import torch
import torch.nn as nn
import torch.nn.functional as F

class LightConvExtra(nn.Module):
    def __init__(self, in_channels, reduction=2):
        super(LightConvExtra, self).__init__()
        mid_channels = max(in_channels // reduction, 8)
        self.block = nn.Sequential(
            nn.Conv2d(in_channels, mid_channels, kernel_size=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(mid_channels, in_channels, kernel_size=3, padding=1),
            nn.ReLU(inplace=True)
        )

    def forward(self, x):
        return x + self.block(x)


class LightAttention(nn.Module):
    def __init__(self, in_channels):
        super(LightAttention, self).__init__()
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.attn = nn.Sequential(
            nn.Conv2d(in_channels, max(in_channels // 32, 4), 1),
            nn.ReLU(inplace=True),
            nn.Conv2d(max(in_channels // 32, 4), in_channels, 1),
            nn.Sigmoid()
        )

    def forward(self, x):
        return x * self.attn(self.pool(x))


class LightAGEGA(nn.Module):
    def __init__(self, in_channels, kernel_size=3, sigma=1.0):
        super(LightAGEGA, self).__init__()
        self.in_channels = in_channels
        self.kernel_size = kernel_size
        self.sigma = sigma
        self.register_buffer('gaussian_kernel', self._make_gaussian_kernel(kernel_size, sigma))

        self.attn = LightAttention(in_channels)
        self.enhance = LightConvExtra(in_channels)

    def _make_gaussian_kernel(self, k, sigma):
        x = torch.arange(k).float() - (k - 1) / 2
        gauss = torch.exp(-0.5 * (x[:, None] ** 2 + x[None, :] ** 2) / (sigma ** 2))
        gauss /= gauss.sum()
        return gauss.view(1, 1, k, k)

    def forward(self, x):
        attn = self.attn(x)
        filt = F.conv2d(x, self.gaussian_kernel.expand(x.size(1), 1, -1, -1),
                        padding=self.kernel_size // 2, groups=x.size(1))
        out = attn * x + (1 - attn) * filt
        return self.enhance(out)


class LightAGEGA_Block(nn.Module):
    def __init__(self, in_channels=384):
        super(LightAGEGA_Block, self).__init__()
        self.agega = LightAGEGA(in_channels)
        self.fuse = nn.Sequential(
            nn.Conv2d(in_channels * 2, in_channels, 1),
            nn.ReLU(inplace=True)
        )

    def forward(self, x):
        enhanced = self.agega(x)
        return self.fuse(torch.cat([x, enhanced], dim=1))
