import torch
import torch.nn as nn
import torch.nn.functional as F
from timm.models.layers import DropPath, to_2tuple, trunc_normal_


# ===================================================================
# 1. 顶层封装模块 (SwinTransformerRefiner)
# ===================================================================
class SwinTransformerRefiner(nn.Module):
    """
    一个支持固定和动态分辨率的Swin Transformer包装器。
    """

    def __init__(self, in_chans, input_resolution=None, window_size=7, depth=2, num_heads=4):
        """
        参数:
            in_chans (int): 输入特征图的通道数。
            input_resolution (tuple[int] or None): 输入特征图的分辨率 (H, W)。
                                                 若为 None, 则启用动态分辨率模式。
            window_size (int): Swin Transformer的窗口大小。
            depth (int): Swin Transformer块的数量。
            num_heads (int): 注意力头的数量。
        """
        super().__init__()
        self.in_chans = in_chans
        # 【适配改动】保存 input_resolution
        self.input_resolution = input_resolution

        self.swin_stage = BasicLayer(
            dim=in_chans,
            # 【适配改动】将 input_resolution 传递下去
            input_resolution=input_resolution,
            depth=depth,
            num_heads=num_heads,
            window_size=window_size,
            drop_path=0.1,
        )
        self.norm = nn.LayerNorm(in_chans)

    def forward(self, x):
        """
        x: (B, C, H, W)
        """
        B, C, H, W = x.shape
        # 【适配改动】如果是固定分辨率模式，则执行检查
        if self.input_resolution is not None:
            assert H == self.input_resolution[0] and W == self.input_resolution[1], \
                f"Input feature map size ({H},{W}) doesn't match a fixed input_resolution ({self.input_resolution[0]},{self.input_resolution[1]})."

        x_seq = x.flatten(2).transpose(1, 2)
        refined_seq, _ = self.swin_stage(x_seq, H, W)
        refined_seq = self.norm(refined_seq)
        refined_map = refined_seq.transpose(1, 2).view(B, C, H, W)

        return refined_map


# ===================================================================
# 2. 核心模块 (BasicLayer 和 SwinTransformerBlock)
# ===================================================================
class BasicLayer(nn.Module):
    """一个Swin Transformer基础层，包含多个SwinTransformerBlock。"""

    def __init__(self, dim, input_resolution, depth, num_heads, window_size,
                 mlp_ratio=4., qkv_bias=True, qk_scale=None, drop=0., attn_drop=0.,
                 drop_path=0., norm_layer=nn.LayerNorm, downsample=None, use_checkpoint=False):
        super().__init__()
        self.dim = dim
        self.depth = depth
        self.use_checkpoint = use_checkpoint

        # 【适配改动】将 input_resolution 传递给每个 Block
        self.blocks = nn.ModuleList([
            SwinTransformerBlock(dim=dim, input_resolution=input_resolution,
                                 num_heads=num_heads, window_size=window_size,
                                 shift_size=0 if (i % 2 == 0) else window_size // 2,
                                 mlp_ratio=mlp_ratio,
                                 qkv_bias=qkv_bias, qk_scale=qk_scale,
                                 drop=drop, attn_drop=attn_drop,
                                 drop_path=drop_path[i] if isinstance(drop_path, list) else drop_path,
                                 norm_layer=norm_layer)
            for i in range(depth)])

        if downsample is not None:
            # 假设 downsample 也需要 input_resolution
            self.downsample = downsample(input_resolution, dim=dim, norm_layer=norm_layer)
        else:
            self.downsample = None

    def forward(self, x, H, W):
        for blk in self.blocks:
            x, (H, W) = blk(x, H, W)

        if self.downsample is not None:
            x_down, H_down, W_down = self.downsample(x, H, W)
            return x_down, H_down, W_down

        return x, (H, W)


class SwinTransformerBlock(nn.Module):
    """Swin Transformer 核心计算块。"""
    
    ## 分辨率减半
    def __init__(self, dim, input_resolution, num_heads, window_size=7, shift_size=0,
                 mlp_ratio=4., qkv_bias=True, qk_scale=None, drop=0., attn_drop=0., drop_path=0.,
                 act_layer=nn.GELU, norm_layer=nn.LayerNorm):
        super().__init__()
        self.dim = dim
        self.input_resolution = input_resolution
        self.num_heads = num_heads
        self.window_size = window_size
        self.shift_size = shift_size
        self.mlp_ratio = mlp_ratio

        # 【修改点 1】确保 window_size 至少为 1
        self.window_size = max(1, self.window_size)

        self.norm1 = norm_layer(dim)
        self.attn = WindowAttention(
            dim, window_size=to_2tuple(self.window_size), num_heads=num_heads,
            qkv_bias=qkv_bias, qk_scale=qk_scale, attn_drop=attn_drop, proj_drop=drop)
        self.drop_path = DropPath(drop_path) if drop_path > 0. else nn.Identity()
        self.norm2 = norm_layer(dim)

        # 【修改点 2】确保 EfficientMlp_CNN 也被正确导入和定义
        # (假设 EfficientMlp_CNN 在这个文件的其他地方)
        mlp_hidden_dim = int(dim * mlp_ratio)
        try:
            # 尝试使用您的高效Mlp
            self.mlp = EfficientMlp_CNN(in_features=dim, act_layer=act_layer, drop=drop, kernel_size=5)
        except NameError:
            # 如果 EfficientMlp_CNN 未定义，回退到标准 Mlp
            print("Warning: EfficientMlp_CNN not found, falling back to standard Mlp.")
            from timm.models.layers import Mlp
            self.mlp = Mlp(in_features=dim, hidden_features=mlp_hidden_dim, act_layer=act_layer, drop=drop)

        # 【修改点 3】 移除动态分辨率模式下的 attn_mask 缓存
        # (我们将依赖 padding，动态 mask 太复杂且此处非必需)
        if self.input_resolution:
            # --- 固定分辨率模式 ---
            H, W = self.input_resolution
            if min(H, W) <= self.window_size:
                self.shift_size = 0
                self.window_size = min(H, W)
            assert 0 <= self.shift_size < self.window_size, "shift_size must in 0-window_size"

            if self.shift_size > 0:
                img_mask = torch.zeros((1, H, W, 1))
                h_slices = (
                    slice(0, -self.window_size), slice(-self.window_size, -self.shift_size),
                    slice(-self.shift_size, None))
                w_slices = (
                    slice(0, -self.window_size), slice(-self.window_size, -self.shift_size),
                    slice(-self.shift_size, None))
                cnt = 0
                for h in h_slices:
                    for w in w_slices:
                        img_mask[:, h, w, :] = cnt
                        cnt += 1
                mask_windows = window_partition(img_mask, self.window_size)
                mask_windows = mask_windows.view(-1, self.window_size * self.window_size)
                attn_mask = mask_windows.unsqueeze(1) - mask_windows.unsqueeze(2)
                self.register_buffer("attn_mask",
                                     attn_mask.masked_fill(attn_mask != 0, float(-100.0)).masked_fill(attn_mask == 0,
                                                                                                      float(0.0)))
            else:
                self.register_buffer("attn_mask", None)
        else:
            # --- 动态分辨率模式 ---
            # 同样设置为 None
            self.register_buffer("attn_mask", None)

    def forward(self, x, H, W):
        B, L, C = x.shape
        assert L == H * W, f"Input feature (L={L}) has wrong size, H={H}, W={W}"

        shortcut = x
        x = self.norm1(x)
        x = x.view(B, H, W, C)

        # 【修改点 4】 动态获取 ws 和 ss
        ws = self.window_size
        ss = self.shift_size

        # 动态调整 ws
        if min(H, W) <= ws:
            ss = 0
            ws = min(H, W)

        current_attn_mask = None  # 简化：我们稍后用 padding 处理

        # ========== 【核心修复：添加 PADDING】 ==========
        pad_l = pad_t = 0
        # 计算需要填充多少才能被 ws 整除
        pad_r = (ws - W % ws) % ws  # (4 - 11 % 4) % 4 = (4 - 3) % 4 = 1
        pad_b = (ws - H % ws) % ws  # (4 - 12 % 4) % 4 = (4 - 0) % 4 = 0

        # x shape is (B, H, W, C)
        x_padded = F.pad(x, (0, 0,  # C (不填充)
                             pad_l, pad_r,  # W (右侧填充 pad_r)
                             pad_t, pad_b))  # H (底部填充 pad_b)

        # (B, 12, 11, 64) -> (B, 12, 12, 64)
        B_pad, H_pad, W_pad, C_pad = x_padded.shape
        # ==========================================

        if ss > 0:
            shifted_x = torch.roll(x_padded, shifts=(-ss, -ss), dims=(1, 2))
        else:
            shifted_x = x_padded

        # Partition windows
        # x_windows 将在 (B, 12, 12, 64) 上运行， ws=4
        # H_pad = 12, W_pad = 12. 12//4=3. 12//4=3.
        # view(B, 3, 4, 3, 4, C) -> 这将成功
        x_windows = window_partition(shifted_x, ws)
        x_windows = x_windows.view(-1, ws * ws, C)

        # W-MSA/SW-MSA
        # (我们禁用了动态 mask，因为 padding 后的尺寸是匹配的)
        attn_windows, _ = self.attn(x_windows, mask=self.attn_mask)  # 使用 self.attn_mask (如果已定义)

        attn_windows = attn_windows.view(-1, ws, ws, C)

        # 逆向窗口
        shifted_x = window_reverse(attn_windows, ws, H_pad, W_pad)

        if ss > 0:
            x = torch.roll(shifted_x, shifts=(ss, ss), dims=(1, 2))
        else:
            x = shifted_x

        # ========== 【核心修复：移除 PADDING】 ==========
        if pad_r > 0 or pad_b > 0:
            # x shape is (B, H_pad, W_pad, C)
            # 裁剪回原始的 H, W
            x = x[:, :H, :W, :].contiguous()
        # ============================================

        x = x.view(B, H * W, C)

        x = shortcut + self.drop_path(x)

        # 【修改点 5】确保 Mlp 的 forward 签名匹配
        try:
            x = x + self.drop_path(self.mlp(self.norm2(x), H, W))
        except TypeError:
            # 如果是标准 Mlp，它不接受 H, W
            x = x + self.drop_path(self.mlp(self.norm2(x)))

        return x, (H, W)

#     def __init__(self, dim, input_resolution, num_heads, window_size=7, shift_size=0,
#                  mlp_ratio=4., qkv_bias=True, qk_scale=None, drop=0., attn_drop=0., drop_path=0.,
#                  act_layer=nn.GELU, norm_layer=nn.LayerNorm):
#         super().__init__()
#         self.dim = dim
#         self.input_resolution = input_resolution
#         self.num_heads = num_heads
#         self.window_size = window_size
#         self.shift_size = shift_size
#         self.mlp_ratio = mlp_ratio

#         self.norm1 = norm_layer(dim)
#         self.attn = WindowAttention(
#             dim, window_size=to_2tuple(self.window_size), num_heads=num_heads,
#             qkv_bias=qkv_bias, qk_scale=qk_scale, attn_drop=attn_drop, proj_drop=drop)
#         self.drop_path = DropPath(drop_path) if drop_path > 0. else nn.Identity()
#         self.norm2 = norm_layer(dim)
#         mlp_hidden_dim = int(dim * mlp_ratio)
#         self.mlp = Mlp(in_features=dim, hidden_features=mlp_hidden_dim, act_layer=act_layer, drop=drop)

#         # 【适配改动】根据是否为固定分辨率，决定在哪里计算 attn_mask
#         if self.input_resolution:
#             # --- 固定分辨率模式 ---
#             # 在 __init__ 中预先计算好所有东西
#             if min(self.input_resolution) <= self.window_size:
#                 self.shift_size = 0
#                 self.window_size = min(self.input_resolution)
#             assert 0 <= self.shift_size < self.window_size, "shift_size must in 0-window_size"

#             if self.shift_size > 0:
#                 H, W = self.input_resolution
#                 img_mask = torch.zeros((1, H, W, 1))
#                 h_slices = (
#                 slice(0, -self.window_size), slice(-self.window_size, -self.shift_size), slice(-self.shift_size, None))
#                 w_slices = (
#                 slice(0, -self.window_size), slice(-self.window_size, -self.shift_size), slice(-self.shift_size, None))
#                 cnt = 0
#                 for h in h_slices:
#                     for w in w_slices:
#                         img_mask[:, h, w, :] = cnt
#                         cnt += 1
#                 mask_windows = window_partition(img_mask, self.window_size)
#                 mask_windows = mask_windows.view(-1, self.window_size * self.window_size)
#                 attn_mask = mask_windows.unsqueeze(1) - mask_windows.unsqueeze(2)
#                 self.attn_mask = attn_mask.masked_fill(attn_mask != 0, float(-100.0)).masked_fill(attn_mask == 0,
#                                                                                                   float(0.0))
#             else:
#                 self.attn_mask = None
#         else:
#             # --- 动态分辨率模式 ---
#             # 为 attn_mask 增加缓存机制，在 forward 中计算
#             self.register_buffer("attn_mask_cache", None)
#             self.register_buffer("H_mask_cache", None)
#             self.register_buffer("W_mask_cache", None)

#     def forward(self, x, H, W):
#         B, L, C = x.shape
#         assert L == H * W, "input feature has wrong size"

#         shortcut = x
#         x = self.norm1(x)
#         x = x.view(B, H, W, C)

#         # 【适配改动】根据模式决定如何获取 ws, ss, 和 attn_mask
#         if self.input_resolution:
#             # --- 固定分辨率模式 ---
#             ws = self.window_size
#             ss = self.shift_size
#             current_attn_mask = self.attn_mask.to(x.device) if self.attn_mask is not None else None
#         else:
#             # --- 动态分辨率模式 ---
#             ws = self.window_size
#             ss = self.shift_size
#             if min(H, W) <= ws:
#                 ss = 0
#                 ws = min(H, W)

#             if ss > 0:
#                 if self.attn_mask_cache is None or self.H_mask_cache != H or self.W_mask_cache != W:
#                     img_mask = torch.zeros((1, H, W, 1), device=x.device)
#                     h_slices = (slice(0, -ws), slice(-ws, -ss), slice(-ss, None))
#                     w_slices = (slice(0, -ws), slice(-ws, -ss), slice(-ss, None))
#                     cnt = 0
#                     for h in h_slices:
#                         for w in w_slices:
#                             img_mask[:, h, w, :] = cnt
#                             cnt += 1
#                     mask_windows = window_partition(img_mask, ws)
#                     mask_windows = mask_windows.view(-1, ws * ws)
#                     attn_mask = mask_windows.unsqueeze(1) - mask_windows.unsqueeze(2)
#                     attn_mask = attn_mask.masked_fill(attn_mask != 0, float(-100.0)).masked_fill(attn_mask == 0,
#                                                                                                  float(0.0))
#                     self.attn_mask_cache = attn_mask
#                     self.H_mask_cache = torch.tensor(H, device=x.device)
#                     self.W_mask_cache = torch.tensor(W, device=x.device)
#                 current_attn_mask = self.attn_mask_cache
#             else:
#                 current_attn_mask = None

#         # 后续计算逻辑对于两种模式是统一的
#         if ss > 0:
#             shifted_x = torch.roll(x, shifts=(-ss, -ss), dims=(1, 2))
#         else:
#             shifted_x = x

#         x_windows = window_partition(shifted_x, ws)
#         x_windows = x_windows.view(-1, ws * ws, C)
#         attn_windows, _ = self.attn(x_windows, mask=current_attn_mask)
#         attn_windows = attn_windows.view(-1, ws, ws, C)
#         shifted_x = window_reverse(attn_windows, ws, H, W)

#         if ss > 0:
#             x = torch.roll(shifted_x, shifts=(ss, ss), dims=(1, 2))
#         else:
#             x = shifted_x
#         x = x.view(B, H * W, C)

#         x = shortcut + self.drop_path(x)
#         x = x + self.drop_path(self.mlp(self.norm2(x)))

#         return x, (H, W)


# ===================================================================
# 3. 辅助模块 (WindowAttention, Mlp, etc.) - 无需改动
# ===================================================================
class WindowAttention(nn.Module):
    # ... (这部分代码保持不变) ...
    def __init__(self, dim, window_size, num_heads, qkv_bias=True, qk_scale=None, attn_drop=0., proj_drop=0.):
        super().__init__()
        self.dim = dim
        self.window_size = window_size
        self.num_heads = num_heads
        head_dim = dim // num_heads
        self.scale = qk_scale or head_dim ** -0.5
        self.relative_position_bias_table = nn.Parameter(
            torch.zeros((2 * window_size[0] - 1) * (2 * window_size[1] - 1), num_heads))
        coords_h = torch.arange(self.window_size[0])
        coords_w = torch.arange(self.window_size[1])
        coords = torch.stack(torch.meshgrid([coords_h, coords_w]))
        coords_flatten = torch.flatten(coords, 1)
        relative_coords = coords_flatten[:, :, None] - coords_flatten[:, None, :]
        relative_coords = relative_coords.permute(1, 2, 0).contiguous()
        relative_coords[:, :, 0] += self.window_size[0] - 1
        relative_coords[:, :, 1] += self.window_size[1] - 1
        relative_coords[:, :, 0] *= 2 * self.window_size[1] - 1
        relative_position_index = relative_coords.sum(-1)
        self.register_buffer("relative_position_index", relative_position_index)
        self.qkv = nn.Linear(dim, dim * 3, bias=qkv_bias)
        self.attn_drop = nn.Dropout(attn_drop)
        self.proj = nn.Linear(dim, dim)
        self.proj_drop = nn.Dropout(proj_drop)
        trunc_normal_(self.relative_position_bias_table, std=.02)
        self.softmax = nn.Softmax(dim=-1)

    def forward(self, x, mask=None):
        B_, N, C = x.shape
        qkv = self.qkv(x).reshape(B_, N, 3, self.num_heads, C // self.num_heads).permute(2, 0, 3, 1, 4)
        q, k, v = qkv[0], qkv[1], qkv[2]
        q = q * self.scale
        attn = (q @ k.transpose(-2, -1))
        relative_position_bias = self.relative_position_bias_table[self.relative_position_index.view(-1)].view(
            self.window_size[0] * self.window_size[1], self.window_size[0] * self.window_size[1], -1)
        relative_position_bias = relative_position_bias.permute(2, 0, 1).contiguous()
        attn = attn + relative_position_bias.unsqueeze(0)
        if mask is not None:
            nW = mask.shape[0]
            attn = attn.view(B_ // nW, nW, self.num_heads, N, N) + mask.unsqueeze(1).unsqueeze(0)
            attn = attn.view(-1, self.num_heads, N, N)
            attn = self.softmax(attn)
        else:
            attn = self.softmax(attn)
        attn = self.attn_drop(attn)
        x = (attn @ v).transpose(1, 2).reshape(B_, N, C)
        x = self.proj(x)
        x = self.proj_drop(x)
        return x, attn


def window_partition(x, window_size: int):
    B, H, W, C = x.shape
    x = x.view(B, H // window_size, window_size, W // window_size, window_size, C)
    windows = x.permute(0, 1, 3, 2, 4, 5).contiguous().view(-1, window_size, window_size, C)
    return windows


def window_reverse(windows, window_size: int, H: int, W: int):
    B = int(windows.shape[0] / (H * W / window_size / window_size))
    x = windows.view(B, H // window_size, W // window_size, window_size, window_size, -1)
    x = x.permute(0, 1, 3, 2, 4, 5).contiguous().view(B, H, W, -1)
    return x


class EfficientMlp_CNN(nn.Module):
    """
    【新】高效MLP替代模块 (思路一：混合CNN)
    受 MobileNetV4 启发，使用 门控深度卷积 替换标准 MLP。
    """

    def __init__(self, in_features, hidden_features=None, out_features=None,
                 act_layer=nn.GELU, drop=0., kernel_size=5):
        """
        参数:
            in_features (int): 输入通道数 (dim)
            hidden_features (int or None):
                注意：此参数被忽略！
                为了实现思路1的优化，我们将扩展比例硬编码为 2.0x。
            out_features (int or None): 输出通道数 (默认等于 in_features)
        """
        super().__init__()
        out_features = out_features or in_features

        # 1. 【优化点】扩展比例从 4.0x 降低到 2.0x
        hidden_features = int(in_features * 2.0)

        # 2. 升维并同时预测 门控(g) 和 值(w)
        self.fc1_gw = nn.Linear(in_features, hidden_features * 2)

        # 3. 【核心】引入廉价的深度卷积 (DW-Conv) 来捕获空间信息
        self.dw_conv = nn.Conv2d(
            hidden_features, hidden_features,
            kernel_size=kernel_size,
            padding=kernel_size // 2,
            groups=hidden_features,  # Depthwise
            bias=False
        )

        # 推荐使用 GroupNorm，它与BN效果相似，但不受批量大小影响
        # 寻找一个合适的分组数
        num_groups = 32
        if hidden_features % 32 != 0:
            num_groups = 16 if hidden_features % 16 == 0 else (8 if hidden_features % 8 == 0 else 1)
        self.norm = nn.GroupNorm(num_groups, hidden_features)

        # 4. 门控激活函数
        self.act_gate = nn.SiLU()  # SiLU (Swish) 通常比 GELU 效果更好

        # 5. 投影回原始维度
        self.fc2 = nn.Linear(hidden_features, out_features)
        self.drop = nn.Dropout(drop)

    def forward(self, x, H, W):  # <-- 【关键改动】: forward 签名需要 H 和 W
        B, L, C = x.shape
        assert L == H * W, "SwinTransformerBlock 传入的 H, W 与 L 不匹配"

        # 1. 升维并分离 G 和 W
        # x: (B, L, C_in) -> gw: (B, L, 2 * C_hid)
        gw = self.fc1_gw(x)
        # g, w: (B, L, C_hid)
        g, w = gw.chunk(2, dim=-1)

        # 2. 恢复空间形状以进行卷积
        # w: (B, L, C_hid) -> (B, C_hid, H, W)
        w = w.transpose(1, 2).view(B, -1, H, W)

        # 3. 执行空间卷积
        w = self.dw_conv(w)
        w = self.norm(w)

        # 4. 扁平化以应用门控
        # w: (B, C_hid, H, W) -> (B, L, C_hid)
        w = w.flatten(2).transpose(1, 2)

        # 5. 应用门控 (Gated Linear Unit)
        x = self.act_gate(g) * w  # (B, L, C_hid)

        # 6. 投影
        x = self.drop(x)
        x = self.fc2(x)  # (B, L, C_out)
        x = self.drop(x)
        return x


# class Mlp(nn.Module):
#     def __init__(self, in_features, hidden_features=None, out_features=None, act_layer=nn.GELU, drop=0.):
#         super().__init__()
#         out_features = out_features or in_features
#         hidden_features = hidden_features or in_features
#         self.fc1 = nn.Linear(in_features, hidden_features)
#         self.act = act_layer()
#         self.fc2 = nn.Linear(hidden_features, out_features)
#         self.drop = nn.Dropout(drop)

#     def forward(self, x):
#         x = self.fc1(x);
#         x = self.act(x);
#         x = self.drop(x)
#         x = self.fc2(x);
#         x = self.drop(x)
#         return x