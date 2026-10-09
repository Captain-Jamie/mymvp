import torch
import torch.nn as nn
from einops import rearrange, repeat

from opencood.models.sub_modules.ASR import AsymmetricSparseReconstruction
from opencood.models.sub_modules.decoupled_feature_compressor import DecoupledFeatureCompressor
from opencood.models.sub_modules.pillar_vfe import PillarVFE
from opencood.models.sub_modules.point_pillar_scatter import PointPillarScatter
from opencood.models.sub_modules.base_bev_backbone import BaseBEVBackbone
from opencood.models.sub_modules.downsample_conv import DownsampleConv
from opencood.models.sub_modules.naive_compress import NaiveCompressor
from opencood.models.sub_modules.mine_fusion_modules import \
    MineFusionEncoder
from opencood.models.sub_modules.fuse_utils import regroup
from opencood.models.sub_modules.token_codec import TokenCodec
from opencood.models.sub_modules.token_quantizer import SelectedTokenQuantizer
import torch.nn.functional as F
import numpy as np

from opencood.models.sub_modules.sampler import SortSampler
from opencood.models.sub_modules.cluster import merge_tokens, cluster_dpc_knn, index_points
import math


def get_selected_cav_feature(x, record_len, selected_cav_id_list):
    cum_sum_len = torch.cumsum(record_len, dim=0)
    split_x = torch.tensor_split(x, cum_sum_len[:-1].cpu())
    out = []
    idx = 0
    for xx in split_x:
        xx = xx[selected_cav_id_list[idx]].unsqueeze(0)
        out.append(xx)
        idx = idx + 1
    return torch.cat(out, dim=0)


def get_ego_feature(x, record_len):
    cum_sum_len = torch.cumsum(record_len, dim=0)
    split_x = torch.tensor_split(x, cum_sum_len[:-1].cpu())
    out = []
    for xx in split_x:
        xx = xx[0].unsqueeze(0)
        out.append(xx)
    return torch.cat(out, dim=0)


def get_fused_ego_feature(x):
    B, N, C, H, W = x.shape
    out = []
    for b in range(B):
        xx = x[b][0].unsqueeze(0)
        out.append(xx)
    return torch.cat(out, dim=0)


class PointPillarMine(nn.Module):
    def __init__(self, args):
        super(PointPillarMine, self).__init__()

        self.max_cav = args['max_cav']
        # PIllar VFE
        self.pillar_vfe = PillarVFE(args['pillar_vfe'],
                                    num_point_features=4,
                                    voxel_size=args['voxel_size'],
                                    point_cloud_range=args['lidar_range'])
        self.scatter = PointPillarScatter(args['point_pillar_scatter'])
        self.backbone = BaseBEVBackbone(args['base_bev_backbone'], 64)
        # used to downsample the feature map for efficient computation
        self.shrink_flag = False
        if 'shrink_header' in args:
            self.shrink_flag = True
            self.shrink_conv = DownsampleConv(args['shrink_header'])
        self.compression = False

        if args['compression'] > 0:
            self.compression = True
            self.naive_compressor = NaiveCompressor(256, args['compression'])

        fusion_args = args['mine_fusion'] if 'mine_fusion' in args else args['ermvp_fusion']
        self.fusion_net = MineFusionEncoder(fusion_args)

        self.cls_head = nn.Conv2d(128 * 2, args['anchor_number'],
                                  kernel_size=1)
        self.reg_head = nn.Conv2d(128 * 2, 7 * args['anchor_number'],
                                  kernel_size=1)

        if args['backbone_fix']:
            self.backbone_fix()

        self.decoupled_feature_compressor = DecoupledFeatureCompressor(in_channels=256)
        self.asr_module = AsymmetricSparseReconstruction(dim=256, num_heads=8)
        token_codec_args = args.get('token_codec', {})
        self.use_token_codec = token_codec_args.get('enable', True)
        self.token_codec = TokenCodec(
            in_dim=256,
            latent_dim=token_codec_args.get('latent_dim', 128),
            hidden_dim=token_codec_args.get('hidden_dim', 256),
            quant_bits=token_codec_args.get('quant_bits', 8),
            use_quantization=token_codec_args.get('use_quantization', False),
            symmetric_quant=token_codec_args.get('symmetric_quant', True),
            residual_mode=token_codec_args.get('residual_mode', True),
            residual_scale_init=token_codec_args.get('residual_scale_init', 0.1),
        ) if self.use_token_codec else None
        self.token_recon_loss_type = token_codec_args.get('recon_loss_type', 'smooth_l1')
        selected_token_quantizer_args = args.get('selected_token_quantizer', {})
        self.use_selected_token_quantizer = selected_token_quantizer_args.get('enable', False)
        self.selected_token_quantizer = SelectedTokenQuantizer(
            quant_bits=selected_token_quantizer_args.get('quant_bits', 8),
            symmetric_quant=selected_token_quantizer_args.get('symmetric_quant', True),
            eps=selected_token_quantizer_args.get('eps', 1e-6),
        ) if self.use_selected_token_quantizer else None
        # 也可以把这个参数放到 args 配置文件里: args.get('compress_ratio', 0.2)
        self.compress_ratio = args.get(
            'compress_ratio',
            args.get('comm', {}).get('compress_ratio', 0.4)
        )

    def backbone_fix(self):
        """
        Fix the parameters of backbone during finetune on timedelay。
        """
        for p in self.pillar_vfe.parameters():
            p.requires_grad = False

        for p in self.scatter.parameters():
            p.requires_grad = False

        for p in self.backbone.parameters():
            p.requires_grad = False

        if self.compression:
            for p in self.naive_compressor.parameters():
                p.requires_grad = False
        if self.shrink_flag:
            for p in self.shrink_conv.parameters():
                p.requires_grad = False

        for p in self.cls_head.parameters():
            p.requires_grad = False
        for p in self.reg_head.parameters():
            p.requires_grad = False

    def forward(self, data_dict):
        voxel_features = data_dict['processed_lidar']['voxel_features']
        voxel_coords = data_dict['processed_lidar']['voxel_coords']
        voxel_num_points = data_dict['processed_lidar']['voxel_num_points']
        record_len = data_dict['record_len']
        spatial_correction_matrix = data_dict['spatial_correction_matrix']

        batch_dict = {'voxel_features': voxel_features,
                      'voxel_coords': voxel_coords,
                      'voxel_num_points': voxel_num_points,
                      'record_len': record_len}
        # n, 4 -> n, c
        batch_dict = self.pillar_vfe(batch_dict)
        # n, c -> N, C, H, W
        batch_dict = self.scatter(batch_dict)
        batch_dict = self.backbone(batch_dict)

        # [1,384,120,360]
        spatial_features_2d = batch_dict['spatial_features_2d']

        if self.shrink_flag:
            spatial_features_2d = self.shrink_conv(spatial_features_2d)
        # [1,384,60,180]

        # # compressor
        # if self.compression:
        #     spatial_features_2d = self.naive_compressor(spatial_features_2d)

        # 1. 获取高质量增强特征和掩码
        refined_feat, mask_logits = self.decoupled_feature_compressor(spatial_features_2d)
        recon_main_terms = []
        recon_cos_terms = []
        recon_energy_terms = []

        # 2. 生成置信度图
        confidence_map = torch.sigmoid(mask_logits)  # [N, 1, H, W]

        # 3. 执行压缩模拟 (TopK 策略)
        if self.compress_ratio >= 1.0:
            # 关键点：1.0 比例下，所有人（Ego和CAV）都用精修过的高质量特征！
            spatial_features_2d = refined_feat
        else:
            # print(f"当前通信压缩比 (compress_ratio): {self.compress_ratio}")

            # 准备一个全零容器，用于存放最终结果
            final_features = torch.zeros_like(refined_feat)

            N, C, H, W = refined_feat.shape
            num_pixels = H * W
            k = int(num_pixels * self.compress_ratio)  # 计算每个CAV允许保留的像素数量

            start_idx = 0
            # 遍历每一个协同场景 (一个场景包含 1个Ego + 多个CAV)
            for num_agents in record_len:

                # --- [步骤 A] 处理 Ego 自车 (索引 0) ---
                # 提取当前场景的主车特征 [1, C, H, W]
                ego_feat = refined_feat[start_idx: start_idx + 1]
                final_features[start_idx] = ego_feat[0]

                # --- [步骤 B] 处理 CAV 协同车 (索引 1 到 n) ---
                if num_agents > 1:
                    cav_feats = refined_feat[start_idx + 1: start_idx + num_agents]  # [m, C, H, W]
                    cav_confs = confidence_map[start_idx + 1: start_idx + num_agents]  # [m, 1, H, W]

                    b_cav = cav_feats.shape[0]
                    cav_confs_flat = cav_confs.view(b_cav, -1)

                    # 1. 找到前 k 个最大置信度的索引 (完美复用！)
                    _, topk_indices = torch.topk(cav_confs_flat, k, dim=1)

                    # 2. 创建 0/1 硬掩码与 STE (保持不变)
                    cav_hard_flat = torch.zeros_like(cav_confs_flat)
                    cav_hard_flat.scatter_(1, topk_indices, 1.0)
                    cav_hard_mask = cav_hard_flat.view(b_cav, 1, H, W)
                    cav_mask_ste = cav_hard_mask - cav_confs.detach() + cav_confs

                    # 3. 截断！得到稀疏的 CAV 特征 (模拟接收到的残缺数据)
                    compressed_cav_feats = cav_feats * cav_mask_ste
                    cav_flat = rearrange(cav_feats, 'b c h w -> b (h w) c')
                    compressed_cav_flat = rearrange(compressed_cav_feats, 'b c h w -> b (h w) c')
                    gather_indices = topk_indices.unsqueeze(-1).expand(-1, -1, C)
                    selected_tokens = torch.gather(compressed_cav_flat, 1, gather_indices)

                    if self.use_token_codec:
                        decoded_tokens, _ = self.token_codec(selected_tokens)
                        target_tokens = torch.gather(cav_flat.detach(), 1, gather_indices)

                        recon_main = TokenCodec.reconstruction_loss(
                            decoded_tokens,
                            target_tokens,
                            loss_type=self.token_recon_loss_type
                        )
                        recon_cos = 1 - F.cosine_similarity(
                            decoded_tokens,
                            target_tokens,
                            dim=-1,
                            eps=1e-6
                        ).mean()
                        recon_energy = F.smooth_l1_loss(
                            decoded_tokens.norm(dim=-1),
                            target_tokens.norm(dim=-1)
                        )

                        recon_main_terms.append(recon_main)
                        recon_cos_terms.append(recon_cos)
                        recon_energy_terms.append(recon_energy)
                        selected_tokens = decoded_tokens
                    elif self.use_selected_token_quantizer:
                        selected_tokens = self.selected_token_quantizer(
                            selected_tokens,
                            enabled=True
                        )

                    compressed_cav_flat = torch.zeros_like(compressed_cav_flat)
                    compressed_cav_flat.scatter_(1, gather_indices, selected_tokens)
                    compressed_cav_feats = rearrange(
                        compressed_cav_flat,
                        'b (h w) c -> b c h w',
                        h=H,
                        w=W
                    )

                    # =======================================================
                    # 🌟 步骤 C: Ego 密集向导重构 (ASR) 🌟
                    # =======================================================
                    # Ego 只有一辆，CAV 有 m 辆。将 Ego 扩充以匹配 Batch 维度进行批量并行修复
                    ego_feat_expanded = ego_feat.expand(b_cav, -1, -1, -1)

                    # 传入 ASR 模块，用密集的主车特征去修复稀疏的协作车特征
                    # 注意：我们直接传 topk_indices，省去了 ASR 内部找特征的时间
                    reconstructed_cav_feats = self.asr_module(
                        ego_dense=ego_feat_expanded,
                        cav_sparse=compressed_cav_feats,
                        topk_indices=topk_indices
                    )

                    # 4. 将修复好的精美特征填回总容器
                    final_features[start_idx + 1: start_idx + num_agents] = reconstructed_cav_feats

                # 指针移动到下一个场景
                start_idx += num_agents

            # 用处理后的特征替换原始特征，供后续融合网络使用
            spatial_features_2d = final_features
        # ------------------------------------------------------------------

        ego_features = get_ego_feature(spatial_features_2d, record_len)

        regroup_feature, mask = regroup(spatial_features_2d,
                                        record_len,
                                        self.max_cav)
        # [1,1,1,1,2]
        com_mask = mask.unsqueeze(1).unsqueeze(2).unsqueeze(3)
        # [1,60,180,1,2]
        com_mask = repeat(com_mask,
                          'b h w c l -> b (h new_h) (w new_w) c l',
                          new_h=regroup_feature.shape[3],
                          new_w=regroup_feature.shape[4])
        
        fused_cls, fused_reg = self.fusion_net(regroup_feature, com_mask)
        psm = self.cls_head(fused_cls)
        rm = self.reg_head(fused_reg)


        # fused_feature = self.fusion_net(regroup_feature, com_mask)

        # psm = self.cls_head(fused_feature)
        # rm = self.reg_head(fused_feature)

        ego_psm = self.cls_head(ego_features)
        ego_rm = self.reg_head(ego_features)

        output_dict = {'psm': psm, 'rm': rm, 'psm_ego': ego_psm, 'rm_ego': ego_rm}
        if recon_main_terms:
            recon_main = torch.stack(recon_main_terms).mean()
            recon_cos = torch.stack(recon_cos_terms).mean()
            recon_energy = torch.stack(recon_energy_terms).mean()
            output_dict['recon_loss'] = recon_main + 0.25 * recon_cos + 0.1 * recon_energy
            output_dict['recon_main_loss'] = recon_main
            output_dict['recon_cos_loss'] = recon_cos
            output_dict['recon_energy_loss'] = recon_energy

        return output_dict
