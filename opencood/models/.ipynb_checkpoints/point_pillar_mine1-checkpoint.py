import torch
import torch.nn as nn
from einops import rearrange, repeat

from opencood.models.sub_modules.TrafAlignCorrector import TrafAlignCorrector
# from opencood.models.sub_modules.AFA import AsynchronousFeatureCorrector
# from opencood.models.sub_modules.AFApro_fw import FeatureWarper
# from opencood.models.sub_modules.AFApro_ctss import AsynchronousFeatureCorrector
from opencood.models.sub_modules.AFApro_ctssm_gpt5 import AsynchronousFeatureCorrector
from opencood.models.sub_modules.DynamicStrip import DynamicStripModule
from opencood.models.sub_modules.pillar_vfe import PillarVFE
from opencood.models.sub_modules.point_pillar_scatter import PointPillarScatter
from opencood.models.sub_modules.base_bev_backbone import BaseBEVBackbone
from opencood.models.sub_modules.downsample_conv import DownsampleConv
from opencood.models.sub_modules.naive_compress import NaiveCompressor
from opencood.models.sub_modules.mine_fusion_modules import \
    MineFusionEncoder
from opencood.models.sub_modules.fuse_utils import regroup
import torch.nn.functional as F
import numpy as np
from opencood.models.sub_modules.sampler import SortSampler
from opencood.models.sub_modules.cluster import merge_tokens,cluster_dpc_knn,index_points
import math

def get_selected_cav_feature(x, record_len, selected_cav_id_list):
    """
    从输入特征中提取每个批次中指定车辆的特征。

    参数:
    x (torch.Tensor): 输入的特征张量，包含所有车辆的特征。
    record_len (torch.Tensor): 每个批次中车辆的数量，用于划分特征。
    selected_cav_id_list (list): 每个批次中要选择的车辆的索引列表。

    返回:
    torch.Tensor: 提取的指定车辆的特征张量。
    """
    # 计算每个批次的累积车辆数量，用于后续划分特征
    cum_sum_len = torch.cumsum(record_len, dim=0)
    # 根据累积车辆数量将输入特征划分为多个批次
    split_x = torch.tensor_split(x, cum_sum_len[:-1].cpu())
    # 用于存储每个批次中指定车辆的特征
    out = []
    # 初始化索引，用于遍历 selected_cav_id_list
    idx = 0
    # 遍历每个批次的特征
    for xx in split_x:
        # 从当前批次中选择指定索引的车辆特征，并增加一个维度
        xx = xx[selected_cav_id_list[idx]].unsqueeze(0)
        # 将选择的特征添加到结果列表中
        out.append(xx)
        # 索引加 1，用于选择下一个批次的指定车辆
        idx = idx + 1
    # 将所有批次的指定车辆特征在第 0 维上拼接起来
    return torch.cat(out, dim=0)

def get_ego_feature(x, record_len):
    """
    从多车特征中提取每个batch中的自车(ego)特征
    
    参数:
    x (torch.Tensor): 所有车辆的特征张量，形状为 (B*N, C, H, W)
    record_len (torch.Tensor): 每个batch中的车辆数量
    
    返回:
    torch.Tensor: 提取的自车特征，形状为 (B, C, H, W)
    """
    # 计算累积车辆数用于分割batch
    cum_sum_len = torch.cumsum(record_len, dim=0)
    # 按batch分割特征张量
    split_x = torch.tensor_split(x, cum_sum_len[:-1].cpu())
    
    out = []
    # 遍历每个batch的特征块
    for xx in split_x:
        # 提取每个batch中的第一个车辆特征（ego vehicle）
        xx = xx[0].unsqueeze(0)  # 添加batch维度
        out.append(xx)
        
    # 沿batch维度拼接所有ego特征
    return torch.cat(out, dim=0)

def get_fused_ego_feature(x):
    """
    从融合后的多车特征中提取自车特征
    
    参数:
    x (torch.Tensor): 融合后的特征张量，形状为 (B, N, C, H, W)
        - B: batch大小
        - N: 每个batch中的车辆数
        - C: 特征通道数
        - H/W: 特征图高/宽
    
    返回:
    torch.Tensor: 提取的自车特征，形状为 (B, C, H, W)
    """
    B,N,C,H,W = x.shape  # 解构输入张量维度
    out = []
    for b in range(B):
       # 提取当前batch中第一个车辆的特征（ego vehicle）
       xx = x[b][0].unsqueeze(0)  # 添加batch维度
       out.append(xx)
    # 沿batch维度拼接所有特征
    return torch.cat(out, dim=0)

class PointPillarMine1(nn.Module):
    def __init__(self, args):
        """
        初始化 PointPillarErmvp 模型。

        参数:
        args (dict): 包含模型配置参数的字典。
        """
        # 调用父类的构造函数
        super(PointPillarMine1, self).__init__()

        # 最大协同车辆数量
        self.max_cav = args['max_cav']
        # 初始化 Pillar VFE 模块，用于提取点云特征
        self.pillar_vfe = PillarVFE(args['pillar_vfe'],
                                    num_point_features=4,
                                    voxel_size=args['voxel_size'],
                                    point_cloud_range=args['lidar_range'])
        # 初始化 PointPillarScatter 模块，用于将点云特征散射到 BEV 特征图上
        self.scatter = PointPillarScatter(args['point_pillar_scatter'])
        # 初始化 BaseBEVBackbone 模块，用于提取 BEV 特征图的特征
        self.backbone = BaseBEVBackbone(args['base_bev_backbone'], 64)
        # 用于下采样特征图以提高计算效率的标志
        self.shrink_flag = False
        # 如果配置中包含 shrink_header，则启用下采样并初始化 DownsampleConv 模块
        if 'shrink_header' in args:
            self.shrink_flag = True
            self.shrink_conv = DownsampleConv(args['shrink_header'])
        # 特征压缩标志
        self.compression = False
        # 如果配置中的 compression 大于 0，则启用特征压缩并初始化 NaiveCompressor 模块
        if args['compression'] > 0:
            self.compression = True
            self.naive_compressor = NaiveCompressor(256, args['compression'])
        # 初始化 ERMVPFusionEncoder 模块，用于特征融合
        self.fusion_net = MineFusionEncoder(args['ermvp_fusion'])
        # 初始化分类头，用于预测目标的类别
        self.cls_head = nn.Conv2d(128 * 2, args['anchor_number'],
                                  kernel_size=1)
        # 初始化回归头，用于预测目标的位置和姿态
        self.reg_head = nn.Conv2d(128 * 2, 7 * args['anchor_number'],
                                  kernel_size=1)
        # 如果配置中 backbone_fix 为 True，则固定骨干网络的参数
        if args['backbone_fix']:
            self.backbone_fix()
        #         # 通信中选择前 k 个特征的比例
        # self.topk_ratio = args['comm']['topk_ratio']
        # # 聚类采样的比例
        # self.cluster_sample_ratio = args['comm']['cluster_sample_ratio']
        # # 初始化 SortSampler 模块，用于特征采样
        # self.sampler = SortSampler(topk_ratio=self.topk_ratio, input_dim=256, score_pred_net='2layer-fc-256')
        # 动态条带卷积模块
        self.dsm = DynamicStripModule(
            d_model=256,  # 匹配spatial_features_2d的通道数
            k1=3,  # 短距离捕捉
            k2=5  # 长距离细节
        )
        # 【新增】实例化你的时序补偿模块
        # 从配置文件中读取参数，更加灵活
        if 'feature_corrector' in args:
            self.use_feature_corrector = args['feature_corrector']['enabled']
            if self.use_feature_corrector:
                # self.feature_corrector = FeatureWarper(
                self.feature_corrector = AsynchronousFeatureCorrector(
                    feature_channels=384,
                    num_history_frames=args['feature_corrector']['num_history_frames']
                )
        else:
            self.use_feature_corrector = False
            
        # 【新增】实例化 TrafAlignCorrector 模块
        self.traf_align_corrector = TrafAlignCorrector(
            feature_channels=384,  # The channel number from your backbone
            time_emb_dim=256,
            field_dim=3,
            kernel_size=3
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
        # 如果禁用补偿模块，或数据中不含时序信息，则走原始的ERMVP流程
        if not self.use_feature_corrector or not data_dict.get('full_sequence_lidar'):
            # 这是你原始的forward逻辑
            voxel_features = data_dict['processed_lidar']['voxel_features']
            voxel_coords = data_dict['processed_lidar']['voxel_coords']
            voxel_num_points = data_dict['processed_lidar']['voxel_num_points']
            record_len = data_dict['record_len']

            batch_dict = {'voxel_features': voxel_features, 'voxel_coords': voxel_coords,
                          'voxel_num_points': voxel_num_points, 'record_len': record_len}
            batch_dict = self.pillar_vfe(batch_dict)
            batch_dict = self.scatter(batch_dict)
            batch_dict = self.backbone(batch_dict)
            spatial_features_2d = batch_dict['spatial_features_2d']

            if self.shrink_flag:
                spatial_features_2d = self.shrink_conv(spatial_features_2d)
            if self.compression:
                spatial_features_2d = self.naive_compressor(spatial_features_2d)

            ego_features = get_ego_feature(spatial_features_2d, record_len)
            # spatial_features_2d = self.dsm(spatial_features_2d)
            regroup_feature, mask = regroup(spatial_features_2d, record_len, self.max_cav)

            com_mask = mask.unsqueeze(1).unsqueeze(2).unsqueeze(3)
            com_mask = repeat(com_mask, 'b h w c l -> b (h new_h) (w new_w) c l',
                              new_h=regroup_feature.shape[3], new_w=regroup_feature.shape[4])

            fused_feature = self.fusion_net(regroup_feature, com_mask)

            psm = self.cls_head(fused_feature)
            rm = self.reg_head(fused_feature)
            ego_psm = self.cls_head(ego_features)
            ego_rm = self.reg_head(ego_features)

            output_dict = {'psm': psm, 'rm': rm, 'psm_ego': ego_psm, 'rm_ego': ego_rm}
            return output_dict

        # =====================【全新的统一处理流程】=====================

        # 1. 一次性处理所有时序帧的Voxel数据
        full_sequence_lidar_dict = data_dict['full_sequence_lidar']
        batch_size = data_dict['batch_size']
        record_len = data_dict['record_len']

        batch_dict_seq = {
            'voxel_features': full_sequence_lidar_dict['voxel_features'],
            'voxel_coords': full_sequence_lidar_dict['voxel_coords'],
            'voxel_num_points': full_sequence_lidar_dict['voxel_num_points'],
            'batch_size': batch_size
        }
        batch_dict_seq = self.pillar_vfe(batch_dict_seq)
        batch_dict_seq = self.scatter(batch_dict_seq)
        batch_dict_seq = self.backbone(batch_dict_seq)

        # 得到一个拍平的、包含所有车辆所有K帧的BEV特征张量: (B*N*K, C, H, W)
        all_bev_features_flat = batch_dict_seq['spatial_features_2d']

        # 2. 将拍平的特征还原出时序维度
        K = self.feature_corrector.num_history_frames
        C, H, W = all_bev_features_flat.shape[1:]
        total_cavs = record_len.sum()

        # 还原成 (B*N, K, C, H, W) 的序列形状
        feature_sequence = all_bev_features_flat.view(total_cavs, K, C, H, W)


        # 3. 准备调用时序补偿模块所需的延迟参数
        # a. 从 data_dict 中获取我们新加的延迟张量
        delays_total_padded = data_dict['delays_total']  # (B, max_cav)
        delays_per_frame_padded = data_dict['delays_per_frame']  # (B, max_cav, K)

        # b. 创建掩码，用于从填充后的张量中筛选出有效数据
        max_cav = delays_total_padded.shape[1]
        arange = torch.arange(max_cav, device=record_len.device).view(1, -1).repeat(batch_size, 1)
        mask = arange < record_len.view(-1, 1)  # (B, max_cav)

        # c. 使用掩码筛选并扁平化延迟张量
        delays_total_flat = delays_total_padded[mask]  # (N,)
        delays_per_frame_flat = delays_per_frame_padded[mask]  # (N, K)

        # d. 【正确调用】使用准备好的三个参数调用 feature_corrector
        compensated_features = self.feature_corrector(
            feature_sequence=feature_sequence,
            delays_total=delays_total_flat,
            delays_per_frame=delays_per_frame_flat
        )
        # compensated_features = self.traf_align_corrector(feature_sequence, time_delay_flat)

        # 4. 后续流程
        # 此时，compensated_features (B*N, C, H, W) 就是我们需要送入融合网络的主特征
        spatial_features_2d = compensated_features

        if self.shrink_flag:
            spatial_features_2d = self.shrink_conv(spatial_features_2d)
        if self.compression:
            spatial_features_2d = self.naive_compressor(spatial_features_2d)

        ego_features = get_ego_feature(spatial_features_2d, record_len)
        # spatial_features_2d = self.dsm(spatial_features_2d)
        regroup_feature, mask = regroup(spatial_features_2d, record_len, self.max_cav)

        com_mask = mask.unsqueeze(1).unsqueeze(2).unsqueeze(3)
        com_mask = repeat(com_mask, 'b h w c l -> b (h new_h) (w new_w) c l',
                          new_h=regroup_feature.shape[3], new_w=regroup_feature.shape[4])

        fused_feature = self.fusion_net(regroup_feature, com_mask)

        psm = self.cls_head(fused_feature)
        rm = self.reg_head(fused_feature)
        ego_psm = self.cls_head(ego_features)
        ego_rm = self.reg_head(ego_features)

        output_dict = {'psm': psm, 'rm': rm, 'psm_ego': ego_psm, 'rm_ego': ego_rm}
        return output_dict
