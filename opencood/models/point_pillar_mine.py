import torch
import torch.nn as nn
from einops import rearrange, repeat

from opencood.models.sub_modules.HSUSCompressor import HSUSCompressor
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

def get_selected_cav_feature(x, record_len,selected_cav_id_list):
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
    B,N,C,H,W = x.shape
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

        self.fusion_net = MineFusionEncoder(args['ermvp_fusion'])

        self.cls_head = nn.Conv2d(128 * 2, args['anchor_number'],
                                  kernel_size=1)
        self.reg_head = nn.Conv2d(128 * 2, 7 * args['anchor_number'],
                                  kernel_size=1)

        if args['backbone_fix']:
            self.backbone_fix()        
        
        self.topk_ratio = args['comm']['topk_ratio']
        self.cluster_sample_ratio = args['comm']['cluster_sample_ratio']
        
        self.sampler = SortSampler(topk_ratio=self.topk_ratio, input_dim=256, score_pred_net='2layer-fc-256')
        
        #    ## DynamicStrip
        self.dsm = DynamicStripModule(
            d_model=256,  # 匹配spatial_features_2d的通道数
            k1=3,  # 短距离捕捉
            k2=9  # 长距离细节
        )
        self.compressor = HSUSCompressor(feature_dim=256, vq_config=None)
        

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

        #compressor and then DynamicStripConv
        if self.compression:
            spatial_features_2d = self.naive_compressor(spatial_features_2d)

        ego_features = get_ego_feature(spatial_features_2d,record_len)
                        
        #应用动态条带卷积
        spatial_features_2d = self.dsm(spatial_features_2d)
        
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
        
        # 压缩通信量
        regroup_feature = self.compressor(regroup_feature, 25.0)
        
        fused_feature = self.fusion_net(regroup_feature, com_mask)
        
        psm = self.cls_head(fused_feature)
        rm = self.reg_head(fused_feature)

        ego_psm = self.cls_head(ego_features)
        ego_rm = self.reg_head(ego_features)

        output_dict = {'psm': psm,
                       'rm': rm,
                       'psm_ego': ego_psm,
                       'rm_ego': ego_rm,
                       }


        return output_dict
