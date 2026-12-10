import torch
import torch.nn as nn
from timm.models.layers import DropPath, to_2tuple, trunc_normal_

from opencood.models.sub_modules.HDSA import HDSA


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
        refined_seq, total_loss_reg, _ = self.swin_stage(x_seq, H, W)
        refined_seq = self.norm(refined_seq)
        refined_map = refined_seq.transpose(1, 2).view(B, C, H, W)

        return refined_map, total_loss_reg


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
        total_loss_reg = 0.0  # <-- 新增

        for blk in self.blocks:
            x, loss_reg, (H, W) = blk(x, H, W)
            total_loss_reg = total_loss_reg + loss_reg  # <-- 新增

        if self.downsample is not None:
            x_down, H_down, W_down = self.downsample(x, H, W)
            return x_down, total_loss_reg, (H_down, W_down)

        return x, total_loss_reg, (H, W)


class SwinTransformerBlock(nn.Module):
    """Swin Transformer 核心计算块。"""

    def __init__(self, dim, input_resolution, num_heads, window_size=7, shift_size=0,
                 mlp_ratio=4., qkv_bias=True, qk_scale=None, drop=0., attn_drop=0., drop_path=0.,
                 act_layer=nn.GELU, norm_layer=nn.LayerNorm):
        super().__init__()
        self.dim = dim
        self.input_resolution = input_resolution
        self.num_heads = num_heads
        self.window_size = window_size
        self.mlp_ratio = mlp_ratio

        self.norm1 = norm_layer(dim)

        self.attn = HDSA(
            dim, num_heads=num_heads, window_size=self.window_size,
            qkv_bias=qkv_bias, qk_scale=qk_scale, attn_drop=attn_drop, proj_drop=drop)

        self.drop_path = DropPath(drop_path) if drop_path > 0. else nn.Identity()
        self.norm2 = norm_layer(dim)
        self.mlp = EfficientMlp_CNN(in_features=dim, act_layer=act_layer, drop=drop, kernel_size=5)


    def forward(self, x, H, W):
        B, L, C = x.shape
        assert L == H * W, "input feature has wrong size"

        shortcut = x
        x = self.norm1(x)
        attn_out, loss_reg = self.attn(x, H, W) # (B, L, C), (scalar)

        x = shortcut + self.drop_path(attn_out)
        x = x + self.drop_path(self.mlp(self.norm2(x), H, W))

        return x, loss_reg, (H, W)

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