import torch
import torch.nn as nn


class SpatialOperation(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(dim, dim, 3, 1, 1, groups=dim),
            nn.BatchNorm2d(dim),
            nn.ReLU(True),
            nn.Conv2d(dim, 1, 1, 1, 0, bias=False),
            nn.Sigmoid(),
        )

    def forward(self, x):
        return x * self.block(x)


class ChannelOperation(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.block = nn.Sequential(
            nn.AdaptiveAvgPool2d((1, 1)),
            nn.Conv2d(dim, dim, 1, 1, 0, bias=False),
            nn.Sigmoid(),
        )

    def forward(self, x):
        return x * self.block(x)


class CASAtt(nn.Module):

    def __init__(self, dim=512, attn_bias=False, proj_drop=0.):
        super().__init__()
        self.qkv = nn.Conv2d(dim, 3 * dim, 1, stride=1, padding=0, bias=attn_bias)
        # 新增缩放因子初始化
        self.scale = dim ** -0.5  # 缩放因子 = 1/√d_k

        self.oper_q = nn.Sequential(
            SpatialOperation(dim),
            ChannelOperation(dim),
        )
        self.oper_k = nn.Sequential(
            SpatialOperation(dim),
            ChannelOperation(dim),
        )
        self.dwc = nn.Conv2d(dim, dim, 3, 1, 1, groups=dim)

        self.proj = nn.Conv2d(dim, dim, 3, 1, 1, groups=dim)
        self.proj_drop = nn.Dropout(proj_drop)

    def forward(self, x):
        x = x.permute(0, 1, 4, 2, 3).contiguous()
        # 原始输入形状: (B, L, D, H, W)
        B, L = x.shape[:2]
        x = x.view(B * L, *x.shape[2:])

        q, k, v = self.qkv(x).chunk(3, dim=1)

        # 修正维度变换逻辑
        q_batch, q_dim, q_h, q_w = q.shape
        q = q.view(B, L, q_dim, q_h, q_w).permute(0, 2, 1, 3, 4)  # [B, C, L, H, W]
        k = k.view(B, L, q_dim, q_h, q_w).permute(0, 2, 1, 3, 4)
        v = v.view(B, L, q_dim, q_h, q_w).permute(0, 2, 1, 3, 4)

        # 注意力计算
        attn = (q @ k.transpose(-2, -1)) * self.scale
        attn = attn.softmax(dim=-1)
        enhanced_v = (attn @ v).permute(0, 2, 1, 3, 4)  # [B, L, C, H, W]

        # 维度恢复
        enhanced_v = enhanced_v.reshape(B * L, q_dim, q_h, q_w)
        v = enhanced_v  # 使用增强后的v

        # 保持原有处理流程
        q = self.oper_q(q.reshape(B * L, q_dim, q_h, q_w))  # 展平维度以适应卷积操作
        k = self.oper_k(k.reshape(B * L, q_dim, q_h, q_w))

        out = self.proj(self.dwc(q + k) * v)
        out = out.view(B, L, *out.shape[1:])
        out = out.permute(0, 1, 3, 4, 2).contiguous()  # 新增维度重排
        return out


if __name__ == "__main__":
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    x = torch.randn(4, 2, 256, 48, 176).to(device)
    x = x.permute(0, 1, 3, 4, 2).contiguous()  # 新增维度重排

    # 初始化模块
    casatt = CASAtt(dim=256).to(device)

    # 预热GPU（防止冷启动误差）
    for _ in range(5):
        _ = casatt(x)

    # 创建CUDA事件计时器（更精确的GPU时间测量）
    start_event = torch.cuda.Event(enable_timing=True)
    end_event = torch.cuda.Event(enable_timing=True)

    # 执行多次取平均
    num_runs = 100
    timings = []

    for _ in range(num_runs):
        torch.cuda.synchronize()  # 等待所有内核完成
        start_event.record()
        output = casatt(x)
        end_event.record()
        torch.cuda.synchronize()  # 确保事件时间戳完成
        timings.append(start_event.elapsed_time(end_event))  # 毫秒为单位

    # 统计结果
    avg_time = sum(timings) / num_runs
    std_time = torch.tensor(timings).std().item()

    print(f"平均前向时间: {avg_time:.2f}ms ± {std_time:.2f}ms (基于{num_runs}次运行)")
    print("输入张量形状:", x.shape)
    print("输出张量形状:", output.shape)
