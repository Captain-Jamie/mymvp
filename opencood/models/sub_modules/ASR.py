import torch
import torch.nn as nn
import torch.nn.functional as F
from einops import rearrange

class AsymmetricSparseReconstruction(nn.Module):
    def __init__(self, dim=256, num_heads=8):
        super().__init__()
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.scale = self.head_dim ** -0.5

        # Ego 多尺度引导
        self.q_proj = nn.Linear(dim, dim)
        self.q_pool3 = nn.AvgPool2d(3, stride=1, padding=1)
        self.q_pool5 = nn.AvgPool2d(5, stride=1, padding=2)

        # CAV 稀疏特征投射
        self.k_proj = nn.Linear(dim, dim)
        self.v_proj = nn.Linear(dim, dim)
        
        # 抗位姿误差层
        self.pose_tolerance = nn.Conv2d(dim, dim, 3, padding=1, groups=dim)

        self.proj = nn.Linear(dim, dim)
        self.norm = nn.LayerNorm(dim)
        
        # 控制补全注入强度（建议初值 0.3~0.6 之间）
        self.inject_scale = nn.Parameter(torch.tensor(0.6))

    # 🌟 注意这里的函数签名，必须是 topk_indices 🌟
    def forward(self, ego_dense, cav_sparse, topk_indices):
        """
        ego_dense: [b_cav, C, H, W] 扩展到与 CAV 数量一致的主车密集特征
        cav_sparse: [b_cav, C, H, W] 已经被 0/1 掩码截断的稀疏特征
        topk_indices: [b_cav, K_len] 直接由外部传入的二维非零特征索引 (例如 [1, 1689])
        """
        B, C, H, W = ego_dense.shape
        N = H * W
        K_len = topk_indices.shape[1] # 直接获取截断长度 (如你的 1689)

        # ==========================================
        # 1. Ego 密集多尺度 Query
        # ==========================================
        ego_ms = ego_dense + self.q_pool3(ego_dense) + self.q_pool5(ego_dense)
        ego_ms = rearrange(ego_ms, 'b c h w -> b (h w) c')
        ego_ms = self.norm(ego_ms)
        q = self.q_proj(ego_ms).reshape(B, N, self.num_heads, self.head_dim).permute(0, 2, 1, 3)

        # ==========================================
        # 2. CAV 稀疏 Key/Value 提取 (基于外部索引)
        # ==========================================
        cav_sparse = cav_sparse + self.pose_tolerance(cav_sparse)
        cav_flat = rearrange(cav_sparse, 'b c h w -> b (h w) c')
        
        # 🌟 核心修正区：直接利用传入的 topk_indices，跳过掩码 reshape 和 topk 🌟
        gather_indices = topk_indices.unsqueeze(-1).expand(-1, -1, C)
        cav_tokens = torch.gather(cav_flat, 1, gather_indices) # 得到 [B, K_len, C]
        
        k = self.k_proj(cav_tokens).reshape(B, K_len, self.num_heads, self.head_dim).permute(0, 2, 1, 3)
        v = self.v_proj(cav_tokens).reshape(B, K_len, self.num_heads, self.head_dim).permute(0, 2, 1, 3)

        # ==========================================
        # 3. 极速稀疏跨注意力计算
        # ==========================================
        attn = (q @ k.transpose(-2, -1)) * self.scale
        attn = attn.softmax(dim=-1)
        
        out = (attn @ v)
        out = rearrange(out, 'b heads n d -> b n (heads d)')
        out = self.proj(out)

        # ==========================================
        # 4. 空间重构与残差加和
        # ==========================================
        reconstructed_cav = rearrange(out, 'b (h w) c -> b c h w', h=H, w=W)

        # ===== 构建 hard mask =====
        hard_mask = torch.zeros((B, N), device=topk_indices.device, dtype=cav_sparse.dtype)
        hard_mask.scatter_(1, topk_indices, 1.0)
        hard_mask = hard_mask.view(B, 1, H, W)
        
        hard_mask = F.max_pool2d(hard_mask, kernel_size=3, stride=1, padding=1)
        missing_mask = 1.0 - hard_mask

        # ===== 只补 missing 区域 =====
        alpha = torch.clamp(self.inject_scale, 0.0, 1.0)
        final_cav_feature = cav_sparse + alpha * reconstructed_cav * missing_mask
        
        return final_cav_feature