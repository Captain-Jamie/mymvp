import time

import torch
import torch.nn as nn
import torch.nn.functional as F


class LayNormal(nn.Module):
    def __init__(self, dim, eps=1e-5):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))
        self.bias = nn.Parameter(torch.zeros(dim))

    def forward(self, x):
        # x: [B, M, C, H, W]
        mean = x.mean(dim=[3, 4], keepdim=True)
        std = x.std(dim=[3, 4], keepdim=True) + self.eps
        x = (x - mean) / std
        return self.weight.view(1, 1, -1, 1, 1) * x + self.bias.view(1, 1, -1, 1, 1)


class AgentMixer(nn.Module):
    def __init__(self, dim, agent_size):
        super().__init__()
        self.num_agents = agent_size
        self.proj = nn.Sequential(
            nn.Linear(dim, dim // 2),
            nn.ReLU(inplace=True),
            nn.Linear(dim // 2, 1)  # 输出一个标量权重
        )

    def forward(self, x):
        # x: [B, M, C, H, W]
        B, M, C, H, W = x.shape
        pooled = x.mean(dim=[3, 4])  # [B, M, C]

        # 计算每个 agent 的权重 [B, M, 1]
        weights = self.proj(pooled)  # [B, M, 1]
        attn = torch.softmax(weights, dim=1)  # 在 agent 维度归一化

        # 加权融合
        fused = (attn * pooled).sum(dim=1)  # [B, C]

        # 融合后的向量 broadcast 回每个 agent，并加权残差连接
        fused = fused.unsqueeze(1).unsqueeze(-1).unsqueeze(-1)  # [B, 1, C, 1, 1]
        out = x + fused  # broadcast to all agents

        return out


class GlobalContextExtractor(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.attn = nn.Sequential(
            nn.Linear(dim, dim // 4),
            nn.ReLU(inplace=True),
            nn.Linear(dim // 4, 1)
        )

    def forward(self, x):
        # x: [B, M, C, H, W]
        B, M, C, H, W = x.shape
        pooled = x.mean(dim=[3, 4])  # [B, M, C]
        weights = self.attn(pooled)  # [B, M, 1]
        attn = torch.softmax(weights, dim=1)  # attention over agents
        global_token = (attn * pooled).sum(dim=1).unsqueeze(-1).unsqueeze(-1)  # [B, C, 1, 1]
        return global_token  # to be broadcasted


class WATT(nn.Module):
    def __init__(self, dim, window_size):
        super().__init__()
        self.dim = dim
        self.window_size = window_size
        self.qkv = nn.Conv2d(dim, dim * 3, 1)
        self.proj = nn.Conv2d(dim, dim, 1)

    def forward(self, x):
        # x: [B*M, C, H, W]
        B, C, H, W = x.shape
        qkv = self.qkv(x).reshape(B, 3, C, H * W).permute(1, 0, 2, 3)
        q, k, v = qkv[0], qkv[1], qkv[2]  # [B, C, N]
        attn = torch.softmax(q.transpose(-2, -1) @ k / (C ** 0.5), dim=-1)
        out = (attn @ v.transpose(-2, -1)).transpose(-2, -1).reshape(B, C, H, W)
        return self.proj(out)


class MLP(nn.Module):
    def __init__(self, dim, mlp_ratio=4.0):
        super().__init__()
        hidden = int(dim * mlp_ratio)
        self.net = nn.Sequential(
            nn.Conv2d(dim, hidden, 1),
            nn.ReLU(inplace=True),
            nn.Conv2d(hidden, dim, 1)
        )

    def forward(self, x):
        return self.net(x)


class LEGM(nn.Module):
    def __init__(self, dim, agent_size, window_size=8, mlp_ratio=4.0):
        super().__init__()
        self.norm1 = LayNormal(dim)
        self.agent_mixer = AgentMixer(dim, agent_size)
        self.global_context = GlobalContextExtractor(dim)
        self.attn = WATT(dim, window_size)
        self.mlp = MLP(dim, mlp_ratio)
        self.downsample = nn.Sequential(
            nn.Conv2d(dim, dim // 2, kernel_size=3, stride=2, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(dim // 2, dim, kernel_size=1)
        )
        self.upsample = nn.Sequential(
            nn.ConvTranspose2d(dim, dim, kernel_size=2, stride=2),  # Learnable upsample
            nn.ReLU(inplace=True)
        )

    def forward(self, x):
        # print("LEGM LEGM LEGM LEGM LEGM LEGM ")
        # x: [B, M, C, H, W]
        # shortcut = x
        x = x.permute(0, 1, 4, 2, 3).contiguous()
        x = self.norm1(x)

        # Multi-agent fusion
        x = self.agent_mixer(x)

        # Flatten agents into batch for attention
        B, M, C, H, W = x.shape
        x = x.reshape(B * M, C, H, W)

        residual = x  # 保存残差连接

        x = self.downsample(x)  # 下采样，减小H,W
        x = self.attn(x)
        x = self.upsample(x)  # 恢复分辨率

        x = x + residual

        x = x.reshape(B, M, C, H, W)

        # Add global context
        global_token = self.global_context(x)  # [B, C, 1, 1]
        x = x + global_token.unsqueeze(1)  # broadcast to all agents

        # MLP + residual
        out = self.mlp(x.view(B * M, C, H, W)).view(B, M, C, H, W)
        out = out.permute(0, 1, 3, 4, 2).contiguous()  # 新增维度重排
        return out
        # return shortcut + out


if __name__ == "__main__":
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    B, M, C, H, W = 4, 2, 256, 48, 176
    x = torch.randn(B, M, C, H, W).to(device)  # 输入张量
    x = x.permute(0, 1, 3, 4, 2).contiguous()  # 新增维度重排
    legm = LEGM(dim=C, agent_size=M).to(device)

    # 预热GPU（防止冷启动误差）
    for _ in range(5):
        _ = legm(x)

    # 创建CUDA事件计时器（更精确的GPU时间测量）
    start_event = torch.cuda.Event(enable_timing=True)
    end_event = torch.cuda.Event(enable_timing=True)

    # 执行多次取平均
    num_runs = 100
    timings = []

    for _ in range(num_runs):
        torch.cuda.synchronize()  # 等待所有内核完成
        start_event.record()
        output = legm(x)
        end_event.record()
        torch.cuda.synchronize()  # 确保事件时间戳完成
        timings.append(start_event.elapsed_time(end_event))  # 毫秒为单位

    # 统计结果
    avg_time = sum(timings) / num_runs
    std_time = torch.tensor(timings).std().item()

    print(f"平均前向时间: {avg_time:.2f}ms ± {std_time:.2f}ms (基于{num_runs}次运行)")
    print("输入张量形状:", x.shape)
    print("输出张量形状:", output.shape)
