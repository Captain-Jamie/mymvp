import torch
import torch.nn as nn
from timm.layers import trunc_normal_

class FFM(nn.Module):
    """
    内存优化 FFM：
    - 使用 nn.MultiheadAttention
    - 支持分块(chunk_size)计算，降低峰值显存
    - 支持空间下采样(sr_ratio)
    """
    def __init__(self, dim, num_heads=8, sr_ratio=1, chunk_size=1024, norm_layer=nn.LayerNorm):
        super().__init__()
        self.dim = dim
        self.sr_ratio = sr_ratio
        self.chunk_size = chunk_size
        # 空间下采样卷积
        if sr_ratio > 1:
            self.sr = nn.Conv2d(dim, dim, kernel_size=sr_ratio+1,
                                stride=sr_ratio, padding=sr_ratio//2, groups=dim)
            self.sr_norm = nn.LayerNorm(dim)
        # 多头注意力模块
        self.attn = nn.MultiheadAttention(embed_dim=dim, num_heads=num_heads, batch_first=True)
        # 融合卷积
        self.channel_emb = nn.Sequential(
            nn.Conv2d(dim * 2, dim, kernel_size=1, bias=False),
            nn.BatchNorm2d(dim)
        )
        self._reset_parameters()

    def _reset_parameters(self):
        # 初始化 multi-head attention
        for p in self.attn.parameters():
            if p.dim() > 1:
                nn.init.xavier_uniform_(p)

    def forward(self, x1, x2):
        B, C, H, W = x1.shape
        # K/V 准备
        if self.sr_ratio > 1:
            x2_ds = self.sr(x2)
            x2_flat = x2_ds.flatten(2).transpose(1, 2)  # [B, N2, C]
            x2_flat = self.sr_norm(x2_flat)
        else:
            x2_flat = x2.flatten(2).transpose(1, 2)    # [B, N2, C]
        # Q 准备
        q_flat = x1.flatten(2).transpose(1, 2)        # [B, N1, C]
        # 分块计算 1->2 cross-attention
        outs1 = []
        for i in range(0, q_flat.size(1), self.chunk_size):
            q_chunk = q_flat[:, i:i+self.chunk_size]  # [B, chunk, C]
            o1, _ = self.attn(q_chunk, x2_flat, x2_flat)
            outs1.append(o1)
        o1 = torch.cat(outs1, dim=1)                # [B, N1, C]
        # 分块计算 2->1 cross-attention
        outs2 = []
        for i in range(0, x2_flat.size(1), self.chunk_size):
            k_chunk = x2_flat[:, i:i+self.chunk_size]
            o2, _ = self.attn(k_chunk, q_flat, q_flat)
            outs2.append(o2)
        o2 = torch.cat(outs2, dim=1)                # [B, N2, C]
        # 重建特征图
        t1 = o1.transpose(1, 2).reshape(B, C, H, W)
        t2 = o2.transpose(1, 2).reshape(B, C, H, W)
        fuse = torch.cat([t1, t2], dim=1)           # [B, 2C, H, W]
        return self.channel_emb(fuse)               # [B, C, H, W]

class EnhancedFFM(nn.Module):
    """
    基于 FFM 的增强融合模块：
    - 支持通道压缩(reduction)
    - 支持空间下采样(spatial_down)
    - 支持注意力分块(chunk_size)
    - 残差连接 & 自适应门控融合
    - LayerNorm 归一化输出
    """
    def __init__(self, dim, num_heads=8, sr_ratio=1, reduction=1, spatial_down=1, chunk_size=1024):
        super().__init__()
        self.spatial_down = spatial_down
        self.reduction = reduction
        mid = dim // reduction
        # 投影至 mid 维度
        self.proj = nn.Linear(dim, mid)
        # 基于 FFM(mid) 的多头注意力融合
        self.ffm = FFM(mid, num_heads, sr_ratio, chunk_size, norm_layer=nn.LayerNorm)
        # 通道恢复
        self.expand = nn.Linear(mid, dim)
        # 自适应门控 (SE-like)
        self.gate = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(dim*2, dim//4, 1),
            nn.ReLU(),
            nn.Conv2d(dim//4, dim*2, 1),
            nn.Sigmoid()
        )
        self.norm = nn.LayerNorm(dim)

    def forward(self, x1, x2):
        B, C, H, W = x1.shape
        # 可选空间下采样，减少 token
        if self.spatial_down > 1:
            x1 = nn.functional.avg_pool2d(x1, self.spatial_down)
            x2 = nn.functional.avg_pool2d(x2, self.spatial_down)
            H, W = H // self.spatial_down, W // self.spatial_down
        # 残差基线
        res = x1 + x2
        # 扁平并投影
        t1 = self.proj(x1.flatten(2).transpose(1,2))  # [B, N, mid]
        t2 = self.proj(x2.flatten(2).transpose(1,2))
        # 重塑回特征图
        y1 = t1.transpose(1,2).reshape(B, -1, H, W)
        y2 = t2.transpose(1,2).reshape(B, -1, H, W)
        # 融合
        fused = self.ffm(y1, y2)  # [B, mid, H, W]
        # 通道恢复
        rec = self.expand(fused.flatten(2).transpose(1,2))
        rec = rec.transpose(1,2).reshape(B, C, H, W)
        # 上采样
        if self.spatial_down > 1:
            rec = nn.functional.interpolate(rec, scale_factor=self.spatial_down,
                                            mode='bilinear', align_corners=False)
            res = nn.functional.interpolate(res, scale_factor=self.spatial_down,
                                            mode='bilinear', align_corners=False)
        # 门控融合
        cat = torch.cat([rec, res], dim=1)
        g = self.gate(cat)
        out = rec * g[:, :C] + res * (1 - g[:, C:])
        # 归一化
        out_flat = out.flatten(2).transpose(1,2)
        out_norm = self.norm(out_flat)
        return out_norm.transpose(1,2).reshape(B, C, H * (self.spatial_down or 1), W * (self.spatial_down or 1))