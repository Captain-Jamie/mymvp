"""
This class is about swap fusion applications
"""
import torch
from einops import rearrange
from torch import nn, einsum
from einops.layers.torch import Rearrange, Reduce
import torch.nn.functional as F

from opencood.models.base_transformer import FeedForward, PreNormResidual
from torch.nn.functional import interpolate as interpolate

class SE(nn.Module):
    """
    Squeeze and excitation block
    """

    def __init__(self,
                 inp,
                 oup,
                 expansion=0.25):
        """
        Args:
            inp: input features dimension.
            oup: output features dimension.
            expansion: expansion ratio.
        """

        super().__init__()
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.fc = nn.Sequential(
            nn.Linear(oup, int(inp * expansion), bias=False),
            nn.GELU(),
            nn.Linear(int(inp * expansion), oup, bias=False),
            nn.Sigmoid()
        )

    def forward(self, x):
        b, c, _, _ = x.size()
        y = self.avg_pool(x).view(b, c)
        y = self.fc(y).view(b, c, 1, 1)
        return x * y
    
class FeatExtract(nn.Module):
    """
    Feature extraction block based on: "Hatamizadeh et al.,
    Global Context Vision Transformers <https://arxiv.org/abs/2206.09959>"
    """
    def __init__(self, dim,strides,keep_dim=False):
        """
        Args:
            dim: feature size dimension.
            keep_dim: bool argument for maintaining the resolution.
        """

        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(dim, dim, 3, 1, 1,
                      groups=dim, bias=False),
            nn.GELU(),
            SE(dim, dim),
            nn.Conv2d(dim, dim, 1, 1, 0, bias=False),
        )
        if not keep_dim:
            self.pool = nn.MaxPool2d(kernel_size=3, stride=strides, padding=1)
        self.keep_dim = keep_dim

    def forward(self, x):
        x = x.contiguous()
        x = x + self.conv(x)
        if not self.keep_dim:
            x = self.pool(x)
        return x
    
class WindowAttentionGlobal(nn.Module):
    """
    Global window attention based on: "Hatamizadeh et al.,
    Global Context Vision Transformers <https://arxiv.org/abs/2206.09959>"
    """
    def __init__(
            self,
            dim = 256,
            dim_head=32,
            dropout=0.,
            agent_size=2,
            window_size=7
    ):
        super().__init__()
        """
        Args:
            dim: feature size dimension.
            num_heads: number of attention head.
            window_size: window size.
            qkv_bias: bool argument for query, key, value learnable bias.
            qk_scale: bool argument to scaling query, key.
            attn_drop: attention dropout rate.
            proj_drop: output dropout rate.
        """
        assert (dim % dim_head) == 0, \
            'dimension should be divisible by dimension per head'
        self.head_dim = dim_head
        self.num_heads = dim // dim_head
        self.scale =  dim_head ** -0.5
        self.window_size = [agent_size, window_size, window_size]
        self.agent_size = agent_size
        self.relative_position_bias_table = nn.Embedding(
            (2 * self.window_size[0] - 1) *
            (2 * self.window_size[1] - 1) *
            (2 * self.window_size[2] - 1),
            self.num_heads)  # 2*Wd-1 * 2*Wh-1 * 2*Ww-1, nH

        # get pair-wise relative position index for
        # each token inside the window
        coords_d = torch.arange(self.window_size[0])
        coords_h = torch.arange(self.window_size[1])
        coords_w = torch.arange(self.window_size[2])
        # 3, Wd, Wh, Ww
        coords = torch.stack(torch.meshgrid(coords_d, coords_h, coords_w))
        coords_flatten = torch.flatten(coords, 1)  # 3, Wd*Wh*Ww

        # 3, Wd*Wh*Ww, Wd*Wh*Ww
        relative_coords = \
            coords_flatten[:, :, None] - coords_flatten[:, None, :]
        # Wd*Wh*Ww, Wd*Wh*Ww, 3
        relative_coords = relative_coords.permute(1, 2, 0).contiguous()
        # shift to start from 0
        relative_coords[:, :, 0] += self.window_size[0] - 1
        relative_coords[:, :, 1] += self.window_size[1] - 1
        relative_coords[:, :, 2] += self.window_size[2] - 1

        relative_coords[:, :, 0] *= \
            (2 * self.window_size[1] - 1) * (2 * self.window_size[2] - 1)
        relative_coords[:, :, 1] *= (2 * self.window_size[2] - 1)
        relative_position_index = relative_coords.sum(-1)  # Wd*Wh*Ww, Wd*Wh*Ww
        self.register_buffer("relative_position_index",
                             relative_position_index)

        self.qkv = nn.Linear(dim, dim * 2)
        # self.attn_drop = nn.Dropout(attn_drop)
        self.proj = nn.Linear(dim, dim)
        self.softmax = nn.Softmax(dim=-1)

        self.to_out = nn.Sequential(
            nn.Linear(dim, dim, bias=False),
            nn.Dropout(dropout)
        )

        self.to_q_global = nn.Sequential(
                FeatExtract(dim,(2,2),keep_dim=False),
                FeatExtract(dim,(2,2), keep_dim=False),
                # FeatExtract(dim, keep_dim=False),
            )
        # self.conv3d = nn.Conv3d(self.max_cav, 1, 1, stride=1, padding=0)
    def forward(self, x,mask=None):
        batch, agent_size, height, width, window_height, window_width, _, device, h \
            = *x.shape, x.device, self.num_heads
        # x.reshape(B, 1, self.N, self.num_heads, self.dim_head).permute(0, 1, 3, 2, 4)
        #[1，2，15，45，4，4，256]
        # print(x.shape)
        x_global = rearrange(x, 'b m x y w1 w2 d -> (b m) d (x w1) (y w2)')
   
        x_global = self.to_q_global(x_global)
        B, C, H, W = x_global.shape

        x_global = rearrange(x_global, '(b m) d (x w1) (y w2) -> b m x y w1 w2 d',
                      m=agent_size,w1=window_height, w2=window_height)
        x_global = rearrange(x_global, 'b l x y w1 w2 d -> b (x y) (l w1 w2) d')
        g_attn = (x_global @ x_global.transpose(-2, -1))
        g_attn = self.softmax(g_attn)*(C**-0.5)

        x_global = einsum('b h i j, b h j d -> b h i d', g_attn, x_global)

        q_global = torch.mean(x_global, dim=1, keepdim=True)
        q_global = q_global.reshape(batch,1,agent_size*window_height*window_height,self.num_heads, self.head_dim).permute(0, 1, 3, 2, 4)
        x = rearrange(x, 'b l x y w1 w2 d -> (b x y) (l w1 w2) d')
        B_, N, C = x.shape
        B = q_global.shape[0]
        head_dim = torch.div(C, self.num_heads, rounding_mode='floor')
        B_dim = torch.div(B_, B, rounding_mode='floor')
        kv = self.qkv(x).reshape(B_, N, 2, self.num_heads, head_dim).permute(2, 0, 3, 1, 4)
        k, v = kv[0], kv[1]
        q_global = q_global.repeat(1, B_dim, 1, 1, 1)
        q = q_global.reshape(B_, self.num_heads, N, head_dim)
        q = q * self.scale
        attn = (q @ k.transpose(-2, -1))


        relative_position_bias = self.relative_position_bias_table(self.relative_position_index)
        # sim = sim + rearrange(bias, 'i j h -> h i j')
        relative_position_bias = relative_position_bias.permute(2, 0, 1).contiguous()
        # print(attn.shape)
        # print(relative_position_bias.shape)
        attn = attn + relative_position_bias.unsqueeze(0)
        # mask shape if exist: b x y w1 w2 e l
        if mask is not None:
            # [675,1,1,32]
            # b x y w1 w2 e l -> (b x y) 1 (l w1 w2)
            mask = rearrange(mask, 'b x y w1 w2 e l -> (b x y) e (l w1 w2)')
            # (b x y) 1 1 (l w1 w2) = b h 1 n
            mask = mask.unsqueeze(1)
            attn = attn.masked_fill(mask == 0, -float('inf'))

        attn = self.softmax(attn)
        # attn = self.attn_drop(attn)
        out = einsum('b h i j, b h j d -> b h i d', attn, v)
        # merge heads
        out = rearrange(out, 'b h (l w1 w2) d -> b l w1 w2 (h d)',
                        l=agent_size, w1=window_height, w2=window_width)

        # combine heads out
        out = self.to_out(out)
        return rearrange(out, '(b x y) l w1 w2 d -> b l x y w1 w2 d',
                         b=batch, x=height, y=width)

class Attention(nn.Module):
    """
    Unit Attention class. Todo: mask is not added yet.

    Parameters
    ----------
    dim: int
        Input feature dimension.
    dim_head: int
        The head dimension.
    dropout: float
        Dropout rate
    agent_size: int
        The agent can be different views, timestamps or vehicles.
    """

    def __init__(
            self,
            dim = 256,
            dim_head=32,
            dropout=0.,
            agent_size=6,
            window_size=7
    ):
        super().__init__()
        assert (dim % dim_head) == 0, \
            'dimension should be divisible by dimension per head'

        self.heads = dim // dim_head
        self.scale = dim_head ** -0.5
        self.window_size = [agent_size, window_size, window_size]

        self.to_qkv = nn.Linear(dim, dim * 3, bias=False)
        self.attend = nn.Sequential(
            nn.Softmax(dim=-1)
        )

        self.to_out = nn.Sequential(
            nn.Linear(dim, dim, bias=False),
            nn.Dropout(dropout)
        )

        self.relative_position_bias_table = nn.Embedding(
            (2 * self.window_size[0] - 1) *
            (2 * self.window_size[1] - 1) *
            (2 * self.window_size[2] - 1),
            self.heads)  # 2*Wd-1 * 2*Wh-1 * 2*Ww-1, nH

        # get pair-wise relative position index for
        # each token inside the window
        coords_d = torch.arange(self.window_size[0])
        coords_h = torch.arange(self.window_size[1])
        coords_w = torch.arange(self.window_size[2])
        # 3, Wd, Wh, Ww
        coords = torch.stack(torch.meshgrid(coords_d, coords_h, coords_w))
        coords_flatten = torch.flatten(coords, 1)  # 3, Wd*Wh*Ww

        # 3, Wd*Wh*Ww, Wd*Wh*Ww
        relative_coords = \
            coords_flatten[:, :, None] - coords_flatten[:, None, :]
        # Wd*Wh*Ww, Wd*Wh*Ww, 3
        relative_coords = relative_coords.permute(1, 2, 0).contiguous()
        # shift to start from 0
        relative_coords[:, :, 0] += self.window_size[0] - 1
        relative_coords[:, :, 1] += self.window_size[1] - 1
        relative_coords[:, :, 2] += self.window_size[2] - 1

        relative_coords[:, :, 0] *= \
            (2 * self.window_size[1] - 1) * (2 * self.window_size[2] - 1)
        relative_coords[:, :, 1] *= (2 * self.window_size[2] - 1)
        relative_position_index = relative_coords.sum(-1)  # Wd*Wh*Ww, Wd*Wh*Ww
        self.register_buffer("relative_position_index",
                             relative_position_index)

    def forward(self, x, mask=None):
        # x shape: b, l, h, w, w_h, w_w, c
        # [1,2,15,45,4,4,256]
        batch, agent_size, height, width, window_height, window_width, _, device, h \
            = *x.shape, x.device, self.heads

        # flatten
        #[675(B*H*W/P^2),32,N*P^2,256 C]


        x = rearrange(x, 'b l x y w1 w2 d -> (b x y) (l w1 w2) d')
        # project for queries, keys, values

        # self.to_qkv(x) ->    C->3C
        # chunk -1 表示沿着最后一个维度进行分割
        q, k, v = self.to_qkv(x).chunk(3, dim=-1)
        # split heads
        # [675,8,32,32]
        #'b' 仍然是批处理维度， 'h' 表示头（head）的数量， 'n' 表示序列长度维度， 'd' 表示每个头的维度
        q, k, v = map(lambda t: rearrange(t, 'b n (h d) -> b h n d', h=h),
                      (q, k, v))
        # scale
        q = q * self.scale

        # sim
        # [675,8,32,32]
        sim = einsum('b h i d, b h j d -> b h i j', q, k)

        # add positional bias
        # [32,32,8]
        bias = self.relative_position_bias_table(self.relative_position_index)
        sim = sim + rearrange(bias, 'i j h -> h i j')

        # mask shape if exist: b x y w1 w2 e l
        if mask is not None:
            # [675,1,1,32]
            # b x y w1 w2 e l -> (b x y) 1 (l w1 w2)
            mask = rearrange(mask, 'b x y w1 w2 e l -> (b x y) e (l w1 w2)')
            # (b x y) 1 1 (l w1 w2) = b h 1 n
            mask = mask.unsqueeze(1)
            #使用 masked_fill 函数，将 sim 中与 mask 中的零值对应的位置的值替换为负无穷（-inf）。这意味着这些位置的注意力权重将被设置为零，即模型不会关注这些位置。
            sim = sim.masked_fill(mask == 0, -float('inf'))

        # attention  Softmax函数
        attn = self.attend(sim)
        # aggregate
        out = einsum('b h i j, b h j d -> b h i d', attn, v)
        # merge heads
        out = rearrange(out, 'b h (l w1 w2) d -> b l w1 w2 (h d)',
                        l=agent_size, w1=window_height, w2=window_width)

        # combine heads out
        out = self.to_out(out)
        return rearrange(out, '(b x y) l w1 w2 d -> b l x y w1 w2 d',
                         b=batch, x=height, y=width)


class EgoGuidedPoseAwareAttention(nn.Module):
    """
    Ego-guided local cross-attention with lightweight pose tolerance.
    """

    def __init__(self,
                 dim=256,
                 dim_head=32,
                 dropout=0.,
                 agent_size=2,
                 window_size=7):
        super().__init__()
        assert (dim % dim_head) == 0, \
            'dimension should be divisible by dimension per head'

        self.heads = dim // dim_head
        self.head_dim = dim_head
        self.scale = dim_head ** -0.5
        self.agent_size = agent_size
        self.window_size = window_size

        # Local refinement absorbs small residual misalignment inside a window.
        self.pose_refine = nn.Sequential(
            nn.Conv2d(dim, dim, 3, padding=1, groups=dim, bias=False),
            nn.GELU(),
            nn.Conv2d(dim, dim, 1, bias=False)
        )
        self.ego_context = nn.Sequential(
            nn.Conv2d(dim, dim, 3, padding=1, groups=dim, bias=False),
            nn.GELU(),
            nn.Conv2d(dim, dim, 1, bias=False)
        )

        self.to_q = nn.Linear(dim, dim, bias=False)
        self.to_k = nn.Linear(dim, dim, bias=False)
        self.to_v = nn.Linear(dim, dim, bias=False)
        self.to_out = nn.Sequential(
            nn.Linear(dim, dim, bias=False),
            nn.Dropout(dropout)
        )

        self.similarity_scale = nn.Parameter(torch.tensor(1.0))
        self.gate_proj = nn.Sequential(
            nn.Linear(dim * 3, dim),
            nn.GELU(),
            nn.Linear(dim, dim),
            nn.Sigmoid()
        )

    def forward(self, x, mask=None):
        batch, agent_size, grid_h, grid_w, window_h, window_w, dim = x.shape
        token_num = window_h * window_w
        num_windows = batch * grid_h * grid_w

        window_maps = rearrange(
            x,
            'b m gh gw wh ww d -> (b gh gw m) d wh ww'
        )
        refined_maps = window_maps + self.pose_refine(window_maps)
        refined_tokens = rearrange(
            refined_maps,
            '(b gh gw m) d wh ww -> (b gh gw) m (wh ww) d',
            b=batch,
            gh=grid_h,
            gw=grid_w,
            m=agent_size,
            wh=window_h,
            ww=window_w
        )

        ego_maps = refined_maps.view(
            batch, grid_h, grid_w, agent_size, dim, window_h, window_w
        )[:, :, :, 0]
        ego_maps = rearrange(ego_maps, 'b gh gw d wh ww -> (b gh gw) d wh ww')
        ego_maps = ego_maps + self.ego_context(ego_maps)
        ego_tokens = rearrange(ego_maps, 'n d wh ww -> n (wh ww) d')

        q = self.to_q(ego_tokens)
        k_input = refined_tokens.reshape(num_windows, agent_size * token_num, dim)
        k = self.to_k(k_input)
        v = self.to_v(k_input)

        q = rearrange(q, 'n t (h d) -> n h t d', h=self.heads)
        k = rearrange(k, 'n s (h d) -> n h s d', h=self.heads)
        v = rearrange(v, 'n s (h d) -> n h s d', h=self.heads)

        attn = einsum('n h t d, n h s d -> n h t s', q, k) * self.scale

        q_norm = F.normalize(ego_tokens, dim=-1)
        k_norm = F.normalize(k_input, dim=-1)
        sim_bias = einsum('n t d, n s d -> n t s', q_norm, k_norm)
        attn = attn + self.similarity_scale * sim_bias.unsqueeze(1)

        if mask is not None:
            key_mask = rearrange(
                mask.squeeze(5),
                'b gh gw wh ww m -> (b gh gw) (m wh ww)',
                m=agent_size
            )
            attn = attn.masked_fill(key_mask.unsqueeze(1).unsqueeze(1) == 0,
                                    -1e4)
            agent_mask = rearrange(
                mask.squeeze(5),
                'b gh gw wh ww m -> (b gh gw) m (wh ww)',
                m=agent_size
            )
        else:
            agent_mask = refined_tokens.new_ones(num_windows,
                                                 agent_size,
                                                 token_num)

        attn = attn.softmax(dim=-1)
        context = einsum('n h t s, n h s d -> n h t d', attn, v)
        context = rearrange(context, 'n h t d -> n t (h d)')
        context = self.to_out(context)

        context = context.unsqueeze(1).expand(-1, agent_size, -1, -1)
        ego_expand = ego_tokens.unsqueeze(1).expand_as(context)
        gate_input = torch.cat([refined_tokens, ego_expand, context], dim=-1)
        gate = self.gate_proj(gate_input) * agent_mask.unsqueeze(-1)

        fused = gate * context + (1.0 - gate) * ego_expand
        fused = fused * agent_mask.unsqueeze(-1)

        return rearrange(
            fused,
            '(b gh gw) m (wh ww) d -> b m gh gw wh ww d',
            b=batch,
            gh=grid_h,
            gw=grid_w,
            m=agent_size,
            wh=window_h,
            ww=window_w
        )

class MineFusionBlockMask(nn.Module):

    def __init__(self,
                 input_dim,
                 mlp_dim,
                 dim_head,
                 window_size,
                 agent_size,
                 drop_out):
        super(MineFusionBlockMask, self).__init__()

        self.window_size = window_size

        self.window_attention = PreNormResidual(input_dim,
                                                Attention(input_dim, dim_head,
                                                          drop_out,
                                                          agent_size,
                                                          window_size))
        self.window_ffd = PreNormResidual(input_dim,
                                          FeedForward(input_dim, mlp_dim,
                                                      drop_out))
        self.grid_attention = PreNormResidual(input_dim,
                                              Attention(input_dim, dim_head,
                                                        drop_out,
                                                        agent_size,
                                                        window_size))
        self.ego_guided_fusion = PreNormResidual(
            input_dim,
            EgoGuidedPoseAwareAttention(input_dim,
                                        dim_head,
                                        drop_out,
                                        agent_size,
                                        window_size)
        )
        self.windowGlobal_ffd = PreNormResidual(input_dim,
                                          FeedForward(input_dim, mlp_dim,
                                                      drop_out))
        self.grid_ffd = PreNormResidual(input_dim,
                                        FeedForward(input_dim, mlp_dim,
                                                    drop_out))
        # self.TokenInitializer = TokenInitializer(input_dim,window_size)
        


    def forward(self, x, mask):
        # x: b l c h w
        # mask: b h w 1 l
        # window attention -> grid attention
        # [1,60,180,1,2]

                # [1,60,180,1,2]
        
        mask_swap = mask

        # mask b h w 1 l -> b x y w1 w2 1 L
        #   [1,15,45,4,4,1,2]
        mask_swap = rearrange(mask_swap,
                              'b (x w1) (y w2) e l -> b x y w1 w2 e l',
                              w1=self.window_size, w2=self.window_size)
        #[1，2，15，45，4，4，256]
        x = rearrange(x, 'b m d (x w1) (y w2) -> b m x y w1 w2 d',
                      w1=self.window_size, w2=self.window_size)
        #[1，2，15，45，4，4，256]
        x = self.window_attention(x, mask=mask_swap)
        x = self.window_ffd(x)
        #[1,2,256,60,180]
        x = rearrange(x, 'b m x y w1 w2 d -> b m d (x w1) (y w2)')
        # print(x.shape)


#         mask_swap = mask
#         # mask b h w 1 l -> b x y w1 w2 1 L
#         #   [1,15,45,4,4,1,2]
#         mask_swap = rearrange(mask_swap,
#                               'b (x w1) (y w2) e l -> b x y w1 w2 e l',
#                               w1=self.window_size, w2=self.window_size)
#         #[1，2，15，45，4，4，256]
#         x = rearrange(x, 'b m d (x w1) (y w2) -> b m x y w1 w2 d',
#                       w1=self.window_size, w2=self.window_size)
#         # x = rearrange(x, 'b m d (w1 x) (w2 y) -> b m x y w1 w2 d',
#         #               w1=self.window_size, w2=self.window_size)
#         #[1，2，15，45，4，4，256]
#         x = self.ego_guided_fusion(x, mask=mask_swap)

#         x = self.windowGlobal_ffd(x)
#         #[1,2,256,60,180]
#         x = rearrange(x, 'b m x y w1 w2 d -> b m d (x w1) (y w2)')
        
        return x

class MineFusionBlock(nn.Module):

    def __init__(self,
                 input_dim,
                 mlp_dim,
                 dim_head,
                 window_size,
                 agent_size,
                 drop_out):
        super(MineFusionBlock, self).__init__()
        # b = batch * max_cav
        self.block = nn.Sequential(
            Rearrange('b m d (x w1) (y w2) -> b m x y w1 w2 d',
                      w1=window_size, w2=window_size),
            PreNormResidual(input_dim, Attention(input_dim, dim_head, drop_out,
                                                 agent_size, window_size)),
            PreNormResidual(input_dim,
                            FeedForward(input_dim, mlp_dim, drop_out)),
            Rearrange('b m x y w1 w2 d -> b m d (x w1) (y w2)'),

            Rearrange('b m d (w1 x) (w2 y) -> b m x y w1 w2 d',
                      w1=window_size, w2=window_size),
            PreNormResidual(input_dim, Attention(input_dim, dim_head, drop_out,
                                                 agent_size, window_size)),
            PreNormResidual(input_dim,
                            FeedForward(input_dim, mlp_dim, drop_out)),
            Rearrange('b m x y w1 w2 d -> b m d (w1 x) (w2 y)'),
        )

    def forward(self, x, mask=None):
        # todo: add mask operation later for mulit-agents
        x = self.block(x)
        return x

class MineFusionEncoder(nn.Module):

    def __init__(self, args):
        super(MineFusionEncoder, self).__init__()

        self.layers = nn.ModuleList([])
        self.depth = args['depth']

        # block related
        input_dim = args['input_dim']
        mlp_dim = args['mlp_dim']
        agent_size = args['agent_size']
        window_size = args['window_size']
        drop_out = args['drop_out']
        dim_head = args['dim_head']

        self.mask = False
        if 'mask' in args:
            self.mask = args['mask']

        for i in range(self.depth):
            if self.mask:
                block = MineFusionBlockMask(input_dim,
                                            mlp_dim,
                                            dim_head,
                                            window_size,
                                            agent_size,
                                            drop_out)

            else:
                block = MineFusionBlock(input_dim,
                                        mlp_dim,
                                        dim_head,
                                        window_size,
                                        agent_size,
                                        drop_out)
            self.layers.append(block)

        self.agent_score = nn.Conv2d(input_dim, 1, kernel_size=1, bias=True)
        
        self.post_norm_cls = nn.LayerNorm(input_dim)
        self.post_proj_cls = nn.Linear(input_dim, input_dim)
        self.post_norm_reg = nn.LayerNorm(input_dim)
        self.post_proj_reg = nn.Linear(input_dim, input_dim)
        # self.post_norm = nn.LayerNorm(input_dim)
        # self.post_proj = nn.Linear(input_dim, input_dim)

    def forward(self, x, mask=None):
        for stage in self.layers:
            x = stage(x, mask=mask)

        ego_feature = x[:, 0]
        score = self.agent_score(x.reshape(-1, x.shape[2], x.shape[3], x.shape[4]))
        score = score.view(x.shape[0], x.shape[1], 1, x.shape[3], x.shape[4])

        if mask is not None:
            agent_mask = mask[:, 0, 0, 0, :].unsqueeze(2).unsqueeze(3).unsqueeze(4)
            score = score.masked_fill(agent_mask == 0, -1e4)
        else:
            agent_mask = 1.0

        weight = torch.softmax(score, dim=1)
        weight = weight * agent_mask
        weight = weight / torch.clamp(weight.sum(dim=1, keepdim=True), min=1e-6)
        
        fused_cls = torch.sum(weight * x, dim=1)
        fused_cls = rearrange(fused_cls, 'b d h w -> b h w d')
        fused_cls = self.post_norm_cls(fused_cls)
        fused_cls = self.post_proj_cls(fused_cls)
        fused_cls = rearrange(fused_cls, 'b h w d -> b d h w')

        # reg branch: mean aggregation
        fused_reg = torch.mean(x, dim=1)
        fused_reg = rearrange(fused_reg, 'b d h w -> b h w d')
        fused_reg = self.post_norm_reg(fused_reg)
        fused_reg = self.post_proj_reg(fused_reg)
        fused_reg = rearrange(fused_reg, 'b h w d -> b d h w')

        return fused_cls, fused_reg

        # fused = torch.sum(weight * x, dim=1)
        # fused = fused + ego_feature
        # fused = rearrange(fused, 'b d h w -> b h w d')
        # fused = self.post_norm(fused)
        # fused = self.post_proj(fused)
        # return rearrange(fused, 'b h w d -> b d h w')
