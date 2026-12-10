import torch.nn as nn
from opencood.models.sub_modules.swin_local import BasicLayer  # 确保从本地文件导入


class SwinTransformerRefiner(nn.Module):
    """
    一个简单的Swin Transformer包装器，用于特征图的空间精炼。
    """

    def __init__(self, in_chans, input_resolution, window_size=7, depth=2, num_heads=4):
        """
        参数:
            in_chans (int): 输入特征图的通道数。
            input_resolution (tuple[int]): 输入特征图的分辨率 (H, W)。
            window_size (int): Swin Transformer的窗口大小。
            depth (int): Swin Transformer块的数量。
            num_heads (int): 注意力头的数量。
        """
        super().__init__()
        self.in_chans = in_chans
        self.input_resolution = input_resolution

        # 【修改】将参数正确传递给BasicLayer
        self.swin_stage = BasicLayer(
            dim=in_chans,
            input_resolution=input_resolution,
            depth=depth,
            num_heads=num_heads,
            window_size=window_size,
            drop_path=0.1,  # 可以根据需要调整
        )
        self.norm = nn.LayerNorm(in_chans)

    def forward(self, x):
        """
        x: (B, C, H, W)
        """
        B, C, H, W = x.shape
        assert H == self.input_resolution[0] and W == self.input_resolution[1], \
            f"Input feature map size ({H},{W}) doesn't match specified input_resolution ({self.input_resolution[0]},{self.input_resolution[1]})."

        # (B, C, H, W) -> (B, H*W, C)
        x_seq = x.flatten(2).transpose(1, 2)

        # Swin Stage处理
        # 【修改】确保将正确的H和W传入
        refined_seq, _ = self.swin_stage(x_seq, H, W)

        # LayerNorm
        refined_seq = self.norm(refined_seq)

        # (B, H*W, C) -> (B, C, H, W)
        refined_map = refined_seq.transpose(1, 2).view(B, C, H, W)

        return refined_map