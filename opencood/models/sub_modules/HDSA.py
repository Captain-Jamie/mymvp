import torch
import torch.nn as nn
import torch.nn.functional as F


class OffsetPredictor(nn.Module):
    """
    预测分层的偏移量：
    1. 全局变换参数 t_params (用于 QA 的矩阵 T)
    2. 逐点残差偏移 delta_p (用于 DSwin 的精调)
    """

    def __init__(self, in_channels, num_heads, window_size=7):
        super().__init__()
        self.num_heads = num_heads
        self.k2 = window_size * window_size

        # 1. 预测全局变换的轻量级网络 (QA思路 [cite: 2108])
        # 我们对每个 head 预测 8 个参数 (t1~t8)，t9=1
        self.global_predictor = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),  # (B, C, 1, 1)
            nn.Conv2d(in_channels, num_heads * 8, 1)  # (B, nH*8, 1, 1)
        )

        # 2. 预测逐点残差的轻量级网络 (DSwin思路 )
        # 我们对每个 head 的 k*k 个点预测 2D 偏移
        self.residual_predictor = nn.Sequential(
            nn.Conv2d(in_channels, in_channels, 3, 1, 1, groups=in_channels, bias=False),
            nn.ReLU(inplace=True),
            nn.Conv2d(in_channels, num_heads * self.k2 * 2, 1)  # (B, nH*k*k*2, H, W)
        )

        # 初始化，使其在训练开始时接近恒等变换
        nn.init.constant_(self.global_predictor[1].weight, 0.)
        nn.init.constant_(self.global_predictor[1].bias, 0.)
        nn.init.constant_(self.residual_predictor[2].weight, 0.)
        nn.init.constant_(self.residual_predictor[2].bias, 0.)

    def forward(self, q_map):
        B, C, H, W = q_map.shape

        # 1. 预测全局变换 t_params (B, nH, 8)
        # (B, nH*8, 1, 1) -> (B, nH, 8)
        t_params = self.global_predictor(q_map).view(B, self.num_heads, 8)

        # 2. 预测残差偏移 delta_p (B, nH, H*W, k*k*2)
        # (B, nH*k*k*2, H, W) -> (B, nH, k*k*2, H*W) -> (B, nH, H*W, k*k*2)
        delta_p = self.residual_predictor(q_map).view(
            B, self.num_heads, self.k2 * 2, H * W
        ).permute(0, 1, 3, 2)

        return t_params, delta_p


class HDSA(nn.Module):
    def __init__(self, dim, num_heads, window_size=7, qkv_bias=True, qk_scale=None, attn_drop=0., proj_drop=0.):
        super().__init__()
        self.dim = dim
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.scale = qk_scale or self.head_dim ** -0.5
        self.window_size = window_size
        self.k2 = window_size * window_size

        self.q_proj = nn.Linear(dim, dim, bias=qkv_bias)
        self.k_proj = nn.Linear(dim, dim, bias=qkv_bias)
        self.v_proj = nn.Linear(dim, dim, bias=qkv_bias)

        self.offset_predictor = OffsetPredictor(dim, num_heads, window_size)

        self.attn_drop = nn.Dropout(attn_drop)
        self.proj = nn.Linear(dim, dim)
        self.proj_drop = nn.Dropout(proj_drop)

        # 1. 生成 p_grid (k*k, 2)
        # 相对坐标，例如从 [-3, -3] 到 [3, 3]
        grid_y, grid_x = torch.meshgrid(
            torch.linspace(- (window_size // 2), window_size // 2, window_size),
            torch.linspace(- (window_size // 2), window_size // 2, window_size),
            indexing='ij'
        )
        self.register_buffer('p_grid', torch.stack([grid_x, grid_y], 2).float().view(self.k2, 2))

        # 2. 生成 p_abs_base (H, W, 2)
        # 绝对坐标基，用于 F.grid_sample
        # 注意：这只适用于固定分辨率。在SwinRefiner的动态模式下，这个应在 forward 中生成。
        # 为了演示，我们先假设 H, W 是已知的，或者在 forward 中动态创建。
        # self.register_buffer('p_abs_base', ...)

    def build_transformation_matrix(self, t_params, B, H, W):
        # t_params: (B, nH, 8)
        # 参考 QA [cite: 964-968, 971]，构建 T (B, nH, 3, 3)
        # t1~t8 分别对应 t_s, t_h, t_r, t_t, t_p [cite: 964-968, 971]
        # 为简化，我们这里只用 6 个参数实现仿射变换 (B, nH, 2, 3)
        # t_params (B, nH, 6)
        # T = torch.zeros(B, self.num_heads, 2, 3, device=t_params.device)
        # T[..., 0, 0] = 1.0 + t_params[..., 0] # scale x
        # T[..., 1, 1] = 1.0 + t_params[..., 1] # scale y
        # T[..., 0, 1] = t_params[..., 2]       # shear x
        # T[..., 1, 0] = t_params[..., 3]       # shear y
        # T[..., 0, 2] = t_params[..., 4] * W   # translate x
        # T[..., 1, 2] = t_params[..., 5] * H   # translate y
        #
        # **使用QA的完整射影变换 [cite: 964-968, 971]**
        t1, t2, t3, t4, t5, t6, t7, t8 = t_params.chunk(8, dim=-1)  # (B, nH, 1)

        # 仿射部分
        T_affine = torch.zeros(B, self.num_heads, 2, 3, device=t_params.device)
        T_affine[..., 0, 0] = (1.0 + t1).squeeze(-1)  # scale x
        T_affine[..., 1, 1] = (1.0 + t2).squeeze(-1)  # scale y
        T_affine[..., 0, 1] = t3.squeeze(-1)  # shear x
        T_affine[..., 1, 0] = t4.squeeze(-1)  # shear y
        T_affine[..., 0, 2] = t5.squeeze(-1) * W  # translate x
        T_affine[..., 1, 2] = t6.squeeze(-1) * H  # translate y

        # 投影部分
        T_proj = torch.zeros(B, self.num_heads, 1, 3, device=t_params.device)
        T_proj[..., 0, 0] = t7.squeeze(-1)
        T_proj[..., 0, 1] = t8.squeeze(-1)
        T_proj[..., 0, 2] = 1.0

        return T_affine, T_proj  # (B, nH, 2, 3), (B, nH, 1, 3)

    def forward(self, x, H, W):
        B, L, C = x.shape
        assert L == H * W, "Input shape mismatch"

        # 1. 生成 Q, K, V 特征图 (B, C, H, W)
        qkv_map = self.q_proj(x) + self.k_proj(x) + self.v_proj(x)  # 只是一个示例，应分开
        q_map = self.q_proj(x).view(B, H, W, C).permute(0, 3, 1, 2)  # (B, C, H, W)
        k_map = self.k_proj(x).view(B, H, W, C).permute(0, 3, 1, 2)  # (B, C, H, W)
        v_map = self.v_proj(x).view(B, H, W, C).permute(0, 3, 1, 2)  # (B, C, H, W)

        # 2. 预测偏移 (QA + DSwin)
        # t_params: (B, nH, 8), delta_p: (B, nH, L, k*k*2)
        t_params, delta_p = self.offset_predictor(q_map)

        # 3. 计算最终采样坐标 p_final

        # 3.1 p_grid: (k2, 2)
        p_grid_h = self.p_grid.unsqueeze(0).unsqueeze(0)  # (1, 1, k2, 2)

        # 3.2 p_coarse: (B, nH, k2, 2)
        # 构建变换矩阵
        T_affine, T_proj = self.build_transformation_matrix(t_params, B, H, W)

        # 将 p_grid 扩展为齐次坐标 (1, 1, k2, 3)
        p_grid_homo = F.pad(p_grid_h, (0, 1), 'constant', 1.0)

        # 应用变换 (B, nH, 2, 3) @ (B, nH, 3, k2) -> (B, nH, 2, k2)
        p_coarse_affine = T_affine @ p_grid_homo.permute(0, 1, 3, 2)
        p_coarse_proj = T_proj @ p_grid_homo.permute(0, 1, 3, 2)  # (B, nH, 1, k2)

        # (B, nH, 2, k2) / (B, nH, 1, k2) -> (B, nH, k2, 2)
        p_coarse = (p_coarse_affine / (p_coarse_proj + 1e-6)).permute(0, 1, 3, 2)

        # 3.3 p_residual: (B, nH, L, k2, 2)
        p_residual = delta_p.view(B, self.num_heads, L, self.k2, 2)

        # 3.4 组合相对偏移
        # p_coarse (B, nH, 1, k2, 2) + p_residual (B, nH, L, k2, 2)
        p_relative = p_coarse.unsqueeze(2) + p_residual

        # 3.5 加上绝对坐标
        # 生成绝对坐标网格 (B, 1, L, 1, 2)
        abs_y, abs_x = torch.meshgrid(torch.arange(H), torch.arange(W), indexing='ij')
        p_abs_base = torch.stack([abs_x, abs_y], 2).to(x.device).float().view(1, 1, L, 1, 2)

        p_final_abs = p_relative + p_abs_base  # (B, nH, L, k2, 2)

        # 3.6 归一化到 [-1, 1] 以便 grid_sample
        p_final_norm = p_final_abs.clone()
        p_final_norm[..., 0] = p_final_norm[..., 0] / (W - 1) * 2 - 1  # 归一化 X
        p_final_norm[..., 1] = p_final_norm[..., 1] / (H - 1) * 2 - 1  # 归一化 Y

        # 4. 采样 K 和 V
        # (B, C, H, W) -> (B*nH, C/nH, H, W)
        k_map_rs = k_map.reshape(B, self.num_heads, self.head_dim, H, W).flatten(0, 1)
        v_map_rs = v_map.reshape(B, self.num_heads, self.head_dim, H, W).flatten(0, 1)

        # (B, nH, L, k2, 2) -> (B*nH, L, k2, 2)
        p_final_norm_rs = p_final_norm.reshape(B * self.num_heads, L, self.k2, 2)

        # (B*nH, C/nH, L, k2) -> (B, nH, C/nH, L, k2)
        k_sampled = F.grid_sample(k_map_rs, p_final_norm_rs, mode='bilinear',
                                  padding_mode='zeros', align_corners=False).view(
            B, self.num_heads, self.head_dim, L, self.k2)
        v_sampled = F.grid_sample(v_map_rs, p_final_norm_rs, mode='bilinear',
                                  padding_mode='zeros', align_corners=False).view(
            B, self.num_heads, self.head_dim, L, self.k2)

        # 5. 计算注意力
        # Q: (B, L, C) -> (B, L, nH, C/nH) -> (B, nH, L, 1, C/nH)
        q = q_map.reshape(B, self.num_heads, self.head_dim, L).permute(0, 1, 3, 2).unsqueeze(-2)
        # K: (B, nH, C/nH, L, k2) -> (B, nH, L, k2, C/nH)
        k = k_sampled.permute(0, 1, 3, 4, 2)
        # V: (B, nH, C/nH, L, k2) -> (B, nH, L, k2, C/nH)
        v = v_sampled.permute(0, 1, 3, 4, 2)

        # Attn: (B, nH, L, 1, k2)
        attn = (q @ k.transpose(-2, -1)) * self.scale
        attn = attn.softmax(dim=-1)
        attn = self.attn_drop(attn)

        # Out: (B, nH, L, 1, C/nH) -> (B, nH, L, C/nH)
        out = (attn @ v).squeeze(-2)

        # (B, nH, L, C/nH) -> (B, L, C)
        out = out.transpose(1, 2).reshape(B, L, C)

        # 6. 计算 QA 正则化损失 [cite: 2167]
        # (B, nH, L, k2, 2) -> (B*nH*L*k2, 2)
        p_norm_flat = p_final_norm.reshape(-1, 2)
        # 惩罚超出 [-1, 1] 范围的坐标
        loss_reg = torch.clamp(torch.abs(p_norm_flat) - 1.0, min=0.0).sum()

        return self.proj_drop(self.proj(out)), loss_reg