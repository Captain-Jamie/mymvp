import torch
import torch.nn as nn
import torch.nn.functional as F

class SemanticScorer(nn.Module):
    """为每个token生成语义重要性权重"""
    def __init__(self, dim):
        super().__init__()
        self.score_proj = nn.Sequential(
            nn.Linear(dim, dim // 2),
            nn.ReLU(inplace=True),
            nn.Linear(dim // 2, 1),
            nn.Sigmoid()
        )
    def forward(self, x):  # x: [B, T, C]
        return self.score_proj(x)  # [B, T, 1]

class VisibilityEncoder(nn.Module):
    """为每个agent生成可信度权重"""
    def __init__(self, dim):
        super().__init__()
        self.fc = nn.Sequential(
            nn.Linear(dim, dim // 2),
            nn.ReLU(inplace=True),
            nn.Linear(dim // 2, 1),
            nn.Sigmoid()
        )
    def forward(self, x):  # x: [B, N, T, C]
        x_avg = x.mean(dim=2)  # [B, N, C]
        w = self.fc(x_avg).squeeze(-1)  # [B, N]
        return w

class AgentCrossAttention(nn.Module):
    """Agent级CrossAttention，跨车融合"""
    def __init__(self, dim, num_heads=4):
        super().__init__()
        self.num_heads = num_heads
        self.dim = dim
        self.head_dim = dim // num_heads
        self.scale = self.head_dim ** -0.5

        self.q_proj = nn.Linear(dim, dim)
        self.k_proj = nn.Linear(dim, dim)
        self.v_proj = nn.Linear(dim, dim)
        self.out_proj = nn.Linear(dim, dim)

    def forward(self, q, k, v, agent_weight=None):
        # q,k,v: [B, N, C] agent维度
        B, N, C = q.shape
        q = self.q_proj(q).reshape(B, N, self.num_heads, self.head_dim).permute(0, 2, 1, 3)  # B, H, N, D
        k = self.k_proj(k).reshape(B, N, self.num_heads, self.head_dim).permute(0, 2, 1, 3)
        v = self.v_proj(v).reshape(B, N, self.num_heads, self.head_dim).permute(0, 2, 1, 3)

        attn = (q @ k.transpose(-2, -1)) * self.scale  # B, H, N, N
        if agent_weight is not None:
            attn = attn * agent_weight.view(B, 1, N, 1)  # 对 Query 维度加权

        attn = F.softmax(attn, dim=-1)
        out = (attn @ v).permute(0, 2, 1, 3).reshape(B, N, C)
        return self.out_proj(out)

class LocalTokenConv(nn.Module):
    """token级局部卷积细化，提升空间信息"""
    def __init__(self, dim, token_h, token_w):
        super().__init__()
        self.dim = dim
        self.token_h = token_h
        self.token_w = token_w
        self.conv = nn.Sequential(
            nn.Conv2d(dim, dim // 2, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(dim // 2),
            nn.ReLU(inplace=True),
            nn.Conv2d(dim // 2, dim, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(dim)
        )
    def forward(self, x):  # x: [B, N, T, C]，T=H*W
        B, N, T, C = x.shape
        x = x.permute(0, 1, 3, 2).contiguous().view(B * N, C, self.token_h, self.token_w)  # [B*N, C, H, W]
        out = self.conv(x)
        out = out.view(B, N, C, self.token_h * self.token_w).permute(0, 1, 3, 2)  # [B, N, T, C]
        return out

class CAI(nn.Module):
    def __init__(self, dim, H=48, W=176, num_heads=4):
        super().__init__()
        self.dim = dim
        self.H = H
        self.W = W
        self.T = H * W

        self.semantic_scorer = SemanticScorer(dim)
        self.visibility_encoder = VisibilityEncoder(dim)
        self.agent_cross_attn = AgentCrossAttention(dim, num_heads)
        self.local_token_conv = LocalTokenConv(dim, H, W)

        # 融合token细节和agent全局特征映射层
        self.fuse_proj = nn.Sequential(
            nn.Linear(dim * 2, dim),
            nn.ReLU(inplace=True)
        )

    def forward(self, x):
        x = x.permute(0, 1, 4, 2, 3).contiguous()
        # x: [B, N, C, H, W]
        B, N, C, H, W = x.shape
        x_tokens = x.view(B, N, C, H * W).permute(0, 1, 3, 2)  # [B, N, T, C]

        # 语义分数加权
        semantic_score = self.semantic_scorer(x_tokens.reshape(B * N, self.T, C)).view(B, N, self.T, 1)
        x_weighted = x_tokens * semantic_score  # 加权token特征

        # agent可信度
        vis_weight = self.visibility_encoder(x_weighted)  # [B, N]

        # agent级全局融合：对每个agent用token加权后做平均得到全局表示
        agent_feat = (x_weighted * semantic_score).mean(dim=2)  # [B, N, C]

        # agent跨车交互融合
        fused_agent_feat = self.agent_cross_attn(agent_feat, agent_feat, agent_feat, agent_weight=vis_weight)  # [B, N, C]

        # token级局部卷积细化
        enhanced_token_feat = self.local_token_conv(x_weighted)  # [B, N, T, C]

        # 融合agent全局信息到token级特征
        fused_agent_feat_exp = fused_agent_feat.unsqueeze(2).expand(-1, -1, self.T, -1)  # [B, N, T, C]

        # 融合并映射
        fused_token = self.fuse_proj(torch.cat([enhanced_token_feat, fused_agent_feat_exp], dim=-1))  # [B, N, T, C]

        # 还原空间维度
        out = fused_token.permute(0, 1, 3, 2).contiguous().view(B, N, C, H, W)
        out = out.permute(0, 1, 3, 4, 2).contiguous()  # 新增维度重排
        return out


if __name__ == "__main__":
    # 模拟输入: B批次，N辆车，每车特征为 C x H x W
    B, N, C, H, W = 2, 3, 256, 48, 176
    x = torch.randn(B, N, C, H, W).cuda()
    x = x.permute(0, 1, 3, 4, 2).contiguous()  # 新增维度重排

    # 初始化SAIC融合模块
    model = CAI(dim=C, num_heads=8).cuda()
    model.eval()

    # GPU预热
    with torch.no_grad():
        for _ in range(5):
            _ = model(x)

    # 计时测试
    starter = torch.cuda.Event(enable_timing=True)
    ender = torch.cuda.Event(enable_timing=True)
    timings = []
    with torch.no_grad():
        for _ in range(10):
            torch.cuda.synchronize()
            starter.record()
            out = model(x)
            ender.record()
            torch.cuda.synchronize()
            timings.append(starter.elapsed_time(ender))

    print("输入形状:", x.shape)
    print("输出形状:", out.shape)
    print(f"平均前向传播耗时: {sum(timings)/len(timings):.2f} ms")