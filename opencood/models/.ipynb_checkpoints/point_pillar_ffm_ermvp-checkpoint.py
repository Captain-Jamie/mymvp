import torch
import torch.nn as nn
from einops import rearrange, repeat

from opencood.models.sub_modules.EGA import AGEGA_Block
from opencood.models.sub_modules.DynamicStripConv import DynamicStripConv
from opencood.models.sub_modules.pillar_vfe import PillarVFE
from opencood.models.sub_modules.point_pillar_scatter import PointPillarScatter
from opencood.models.sub_modules.base_bev_backbone import BaseBEVBackbone
from opencood.models.sub_modules.downsample_conv import DownsampleConv
from opencood.models.sub_modules.naive_compress import NaiveCompressor
from opencood.models.sub_modules.FFM_ERMVP_Fusion import FFMERMVPFusionEncoder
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

class PointPillarFFMErmvp(nn.Module):
    def __init__(self, args):
        """
        初始化 PointPillarFFMErmvp 模型。

        参数:
        args (dict): 包含模型配置参数的字典。
        """
        # 调用父类的构造函数
        super(PointPillarFFMErmvp, self).__init__()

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
        
        # 初始化 FFMERMVPFusionEncoder 模块，用于特征融合
        # 添加FFM特定参数
        ffm_ermvp_args = args['ermvp_fusion'].copy()
        ffm_ermvp_args['reduction'] = args.get('ffm_reduction', 1)
        ffm_ermvp_args['sr_ratio'] = args.get('ffm_sr_ratio', 1)
        self.fusion_net = FFMERMVPFusionEncoder(ffm_ermvp_args)
        
        # 初始化分类头，用于预测目标的类别
        self.cls_head = nn.Conv2d(128 * 2, args['anchor_number'],
                                  kernel_size=1)
        # 初始化回归头，用于预测目标的位置和姿态
        self.reg_head = nn.Conv2d(128 * 2, 7 * args['anchor_number'],
                                  kernel_size=1)
        # 如果配置中 backbone_fix 为 True，则固定骨干网络的参数
        if args['backbone_fix']:
            self.backbone_fix()
        
        # 通信中选择前 k 个特征的比例
        self.topk_ratio = args['comm']['topk_ratio']
        # 聚类采样的比例
        self.cluster_sample_ratio = args['comm']['cluster_sample_ratio']
        # 初始化 SortSampler 模块，用于特征采样
        self.sampler = SortSampler(topk_ratio=self.topk_ratio, input_dim=256, score_pred_net='2layer-fc-256')

        # 初始化注意力引导的边缘高斯聚合模块
        self.agega_module = AGEGA_Block(
            kernel_sizes=[3, 5],
            sigmas=[0.8, 1.2],
            feature_extra=True
        )

        # 动态条带卷积模块
        self.dynamic_strip_conv = DynamicStripConv(
            dim=256,  # 匹配spatial_features_2d的通道数
            k1=3,  # 短距离捕捉
            k2=5  # 长距离细节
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
        """
        模型的前向传播方法。

        参数:
        data_dict (dict): 包含输入数据的字典，应包含以下键：
            - 'processed_lidar': 包含处理后的激光雷达数据，其中又包含：
                - 'voxel_features': 体素特征
                - 'voxel_coords': 体素坐标
                - 'voxel_num_points': 每个体素中的点数
            - 'record_len': 每个批次中的车辆数量
            - 'spatial_correction_matrix': 空间校正矩阵

        返回:
        dict: 包含输出结果的字典，包含以下键：
            - 'psm': 融合特征的分类预测结果
            - 'rm': 融合特征的回归预测结果
            - 'psm_ego': 自车特征的分类预测结果
            - 'rm_ego': 自车特征的回归预测结果
        """
        # 从输入数据字典中提取体素特征、体素坐标、每个体素的点数、记录长度和空间校正矩阵
        voxel_features = data_dict['processed_lidar']['voxel_features']
        voxel_coords = data_dict['processed_lidar']['voxel_coords']
        voxel_num_points = data_dict['processed_lidar']['voxel_num_points']
        record_len = data_dict['record_len']
        spatial_correction_matrix = data_dict['spatial_correction_matrix']

        # 创建一个新的字典 batch_dict，用于存储后续处理所需的数据
        batch_dict = {'voxel_features': voxel_features,
                      'voxel_coords': voxel_coords,
                      'voxel_num_points': voxel_num_points,
                      'record_len': record_len}
        # 通过 Pillar VFE 模块处理体素特征，将其从 n, 4 转换为 n, c
        batch_dict = self.pillar_vfe(batch_dict)
        # 通过 PointPillarScatter 模块将特征散射到 BEV 特征图上，将其从 n, c 转换为 N, C, H, W
        batch_dict = self.scatter(batch_dict)
        # 通过 BaseBEVBackbone 模块提取 BEV 特征图的特征
        batch_dict = self.backbone(batch_dict)
        
        # 从 batch_dict 中提取 2D 空间特征
        spatial_features_2d = batch_dict['spatial_features_2d']

        # 应用注意力引导的边缘高斯聚合
        # spatial_features_2d = self.agega_module(spatial_features_2d)

        # 如果启用了下采样标志，则通过 DownsampleConv 模块对 2D 空间特征进行下采样
        if self.shrink_flag:
            spatial_features_2d = self.shrink_conv(spatial_features_2d)
        # 此时 spatial_features_2d 的形状为 [1,384,60,180]

        # 如果启用了特征压缩标志，则通过 NaiveCompressor 模块对 2D 空间特征进行压缩，并在特征压缩后加入条带卷积
        if self.compression:
            spatial_features_2d = self.naive_compressor(spatial_features_2d)
            # spatial_features_2d = self.dynamic_strip_conv(spatial_features_2d)

        # 获取 2D 空间特征的形状
        N, C, H, W = spatial_features_2d.shape
        
        # 初始化距离优先级张量，用于后续采样
        dis_priority = torch.ones([N, H, W]).to('cuda')
        # 初始化索引张量，用于后续采样
        idx = torch.arange(H * W).repeat(N, 1, 1).permute(2, 0, 1).to('cuda')
        # 通过 SortSampler 模块进行特征采样，得到采样后的特征、采样损失、排序置信度和位置嵌入
        src, sample_reg_loss, sort_confidence_topk, pos_embed = self.sampler(spatial_features_2d, idx, None, dis_priority)
        # 调整采样后特征的维度顺序
        src = src.permute(1, 0, 2)
        # 获取采样后特征的长度
        _, s_len, _ = src.shape
        
        # 计算聚类数量
        cluster_num = max(math.ceil(s_len * self.cluster_sample_ratio), 1)

        # 通过 DPC-KNN 聚类算法对采样后的特征进行聚类，得到聚类索引和聚类数量
        idx_cluster, cluster_num = cluster_dpc_knn(src, cluster_num, 10)
        # 合并聚类后的特征，得到合并后的特征和索引
        down_dict, idx = merge_tokens(src, idx_cluster, cluster_num, sort_confidence_topk.unsqueeze(2))
        idxxs = []
        # 遍历每个批次，获取对应的索引
        for b in range(N):
            i = torch.arange(s_len)
            idxxs.append(idx[b][i])
        idxxs = torch.vstack(idxxs)

        # 根据索引从合并后的特征中获取对应的特征
        src = index_points(down_dict, idxxs)
        # 调整特征的维度顺序
        src = src.permute(0, 2, 1)
      
        # 调整位置嵌入的维度顺序
        pos_embed = pos_embed.permute(1, 2, 0)
        
        batch_spatial_features = []
        # 遍历每个车辆的特征
        for cav_idx in range(N):
            index = cav_idx
            for i, ele in enumerate(record_len):
                if index < ele:
                    break
                index = index - ele
            # 初始化空间特征张量
            spatial_feature = torch.zeros(
                C, H * W,
                dtype=src.dtype,
                device=src.device)
            # 将采样后的特征填充到空间特征张量中
            spatial_feature[:, pos_embed[cav_idx][0]] = src[cav_idx]

            # 如果是自车，则直接使用 2D 空间特征
            if index == 0:
                spatial_feature = spatial_features_2d[cav_idx].flatten(1)
            # 将处理后的空间特征添加到列表中
            batch_spatial_features.append(spatial_feature)

        # 将列表中的空间特征堆叠成一个张量
        batch_spatial_features = \
            torch.stack(batch_spatial_features, 0)
        # 调整空间特征的形状
        batch_spatial_features = \
            batch_spatial_features.view(N, C, H, W)
        
        # 提取自车的特征
        ego_features = get_ego_feature(spatial_features_2d, record_len)
        
        # 对空间特征进行重新分组，得到分组后的特征和掩码
        regroup_feature, mask = regroup(spatial_features_2d,
                                        record_len,
                                        self.max_cav)
        # 扩展掩码的维度
        com_mask = mask.unsqueeze(1).unsqueeze(2).unsqueeze(3)
        # 重复扩展掩码的维度
        com_mask = repeat(com_mask,
                          'b h w c l -> b (h new_h) (w new_w) c l',
                          new_h=regroup_feature.shape[3],
                          new_w=regroup_feature.shape[4])
        
        # 通过 FFMERMVPFusionEncoder 模块对分组后的特征进行融合
        fused_feature = self.fusion_net(regroup_feature, com_mask)
        
        # 通过分类头对融合后的特征进行分类预测
        psm = self.cls_head(fused_feature)
        # 通过回归头对融合后的特征进行回归预测
        rm = self.reg_head(fused_feature)

        # 通过分类头对自车特征进行分类预测
        ego_psm = self.cls_head(ego_features)
        # 通过回归头对自车特征进行回归预测
        ego_rm = self.reg_head(ego_features)

        # 创建输出字典，包含分类和回归预测结果
        output_dict = {'psm': psm,
                       'rm': rm,
                       'psm_ego': ego_psm,
                       'rm_ego': ego_rm,
                       }

        return output_dict
