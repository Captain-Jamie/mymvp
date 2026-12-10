import torch
from torch import nn


def calculate_comm_volume(packed_message, feature_dim, vq_config=None):
    # 结构化部分通信量 (索引 + 特征)
    # 假设索引用2字节整数 (short)
    bytes_struct_indices = packed_message['struct_indices'].numel() * 2
    bytes_struct_features = packed_message['struct_features'].numel() * 4 # float32

    # 非结构化部分通信量
    bytes_unstruct_indices = packed_message['unstruct_indices'].numel() * 2

    if vq_config and vq_config['enabled']:
        # VQ模式下只传输1字节的索引
        bytes_unstruct_data = packed_message['unstruct_data'].numel() * 1
    else:
        bytes_unstruct_data = packed_message['unstruct_data'].numel() * 4 # float32

    total_bytes = bytes_struct_indices + bytes_struct_features + bytes_unstruct_indices + bytes_unstruct_data

    # 转换为 log2 scale
    comm_volume_log2 = torch.log2(torch.tensor(total_bytes, dtype=torch.float32))

    return comm_volume_log2

class HSUSCompressor(nn.Module):
    def __init__(self, feature_dim, vq_config=None):
        """
        HSUS 压缩模块初始化.
        参数不从yaml读取，在此处直接设置.

        Args:
            feature_dim (int): BEV特征图的通道维度.
            vq_config (dict, optional): VQ量化配置.
                例如: {'enabled': True, 'codebook_size': 256, 'embedding_dim': 16}
                如果为None，则非结构化点传输原始特征.
        """
        super(HSUSCompressor, self).__init__()
        self.feature_dim = feature_dim
        self.vq_config = vq_config

        # 轻量化置信度预测头 (可以与主检测头共享部分参数以加速)
        self.confidence_head = nn.Conv2d(feature_dim, 1, kernel_size=3, padding=1)

        # 形态学膨胀核
        self.dilation_kernel = torch.ones(5, 5)

        # 如果启用VQ，初始化码本
        if self.vq_config and self.vq_config['enabled']:
            self.codebook = nn.Embedding(vq_config['codebook_size'], vq_config['embedding_dim'])
            # 用于将原始特征映射到VQ嵌入维度的线性层
            self.vq_projector = nn.Linear(feature_dim, vq_config['embedding_dim'])
            # 用于从VQ嵌入维度重建特征的线性层
            self.vq_reconstructor = nn.Linear(vq_config['embedding_dim'], feature_dim)

    def _calculate_budget(self, comm_volume_target_log2, strategy_midpoint_log2=19.0):
        """根据目标通信量和策略，计算结构化/非结构化点的预算."""

        # 1. 计算总点数预算
        # 假设非结构化点用VQ（1字节索引），结构化点用float32（D*4字节）
        # 这是一个简化模型，实际可以更复杂
        # 为了简化，我们先假设都传输原始特征 (4 bytes per channel)
        bytes_per_point = self.feature_dim * 4
        total_points_budget = (2 ** comm_volume_target_log2) / bytes_per_point

        # 2. 根据带宽位置决定策略比例 (从非结构化为主 -> 结构化为主)
        # alpha是分配给结构化区域的预算比例
        # 使用一个线性插值函数来平滑过渡
        low_bw_log2 = 14.0
        high_bw_log2 = 25.0

        # 将当前带宽映射到[0, 1]区间
        current_pos = (comm_volume_target_log2 - low_bw_log2) / (high_bw_log2 - low_bw_log2)

        # 在低带宽时，alpha很小(如0.1)；高带宽时，alpha很大(如0.9)
        alpha = 0.1 + 0.8 * current_pos

        num_structured = int(total_points_budget * alpha)
        num_unstructured = int(total_points_budget * (1 - alpha))

        return num_structured, num_unstructured

    def compress(self, bev_feature, comm_volume_target_log2):
        """
        压缩BEV特征图.

        Args:
            bev_feature (Tensor): 输入的BEV特征图, shape [C, H, W].
            comm_volume_target_log2 (float): 目标通信量 (log2 scale).

        Returns:
            dict: 包含压缩后信息的字典.
        """
        # 0. 计算预算
        num_structured, num_unstructured = self._calculate_budget(comm_volume_target_log2)

        # 1. 生成重要性地图
        confidence_map = torch.sigmoid(self.confidence_head(bev_feature.unsqueeze(0))).squeeze(0)  # [1, H, W]

        # 2. 识别和编码结构化区域
        # 阈值可以设为固定值或自适应
        struct_mask = (confidence_map > 0.7).float()
        # struct_mask = morph_dilation(struct_mask, self.dilation_kernel) # 可选的形态学操作

        struct_indices = torch.nonzero(struct_mask.squeeze(0))  # shape [N_struct_candidates, 2]

        # 如果候选点超出预算，进行采样；否则全选
        if len(struct_indices) > num_structured:
            # 根据置信度进行加权采样
            weights = confidence_map[0, struct_indices[:, 0], struct_indices[:, 1]]
            sampled_indices_idx = torch.multinomial(weights, num_structured, replacement=False)
            struct_indices = struct_indices[sampled_indices_idx]

        struct_features = bev_feature[:, struct_indices[:, 0], struct_indices[:, 1]].T  # [N_struct, C]

        # 3. 识别和编码非结构化关键点
        # 在剩余区域中寻找关键点
        residual_confidence = confidence_map * (1 - struct_mask)

        # Top-K 选择
        residual_flat = residual_confidence.view(-1)
        _, topk_indices_flat = torch.topk(residual_flat, num_unstructured)
        unstruct_indices_y = topk_indices_flat // bev_feature.shape[2]
        unstruct_indices_x = topk_indices_flat % bev_feature.shape[2]
        unstruct_indices = torch.stack([unstruct_indices_y, unstruct_indices_x], dim=1)  # [K, 2]

        unstruct_features = bev_feature[:, unstruct_indices[:, 0], unstruct_indices[:, 1]].T  # [K, C]

        # [可选] 对非结构化特征进行VQ
        if self.vq_config and self.vq_config['enabled']:
            projected_features = self.vq_projector(unstruct_features)
            # 找到最近的码字索引
            distances = torch.cdist(projected_features, self.codebook.weight)  # [K, codebook_size]
            unstruct_vq_indices = torch.argmin(distances, dim=1)  # [K]
            # 传输的将是unstruct_vq_indices而不是unstruct_features
            packed_unstruct_data = unstruct_vq_indices
        else:
            packed_unstruct_data = unstruct_features

        # 4. 打包消息
        packed_message = {
            'struct_indices': struct_indices,  # [N_struct, 2]
            'struct_features': struct_features,  # [N_struct, C]
            'unstruct_indices': unstruct_indices,  # [K, 2]
            'unstruct_data': packed_unstruct_data  # [K, C] or [K] if VQ
        }
        return packed_message

    def decompress(self, packed_message, height, width):
        """解压消息并重建BEV特征图."""

        reconstructed_feature = torch.zeros(self.feature_dim, height, width,
                                            device=packed_message['struct_indices'].device)

        # 填充结构化特征
        s_indices = packed_message['struct_indices']
        s_features = packed_message['struct_features']
        reconstructed_feature[:, s_indices[:, 0], s_indices[:, 1]] = s_features.T

        # 填充非结构化特征
        u_indices = packed_message['unstruct_indices']
        u_data = packed_message['unstruct_data']

        if self.vq_config and self.vq_config['enabled']:
            # 从码本重建特征
            decoded_features = self.codebook(u_data)
            u_features = self.vq_reconstructor(decoded_features)
        else:
            u_features = u_data

        reconstructed_feature[:, u_indices[:, 0], u_indices[:, 1]] = u_features.T

        return reconstructed_feature

    def forward(self, x, target_comm_volume_log2):
        """
        前向传播函数，用于压缩和解压缩BEV特征图.
        Args:
            x (Tensor): 输入的BEV特征图, shape [C, H, W].
            target_comm_volume_log2 (float): 目标通信量 (log2 scale).
        Returns:
            dict: 包含压缩和解压缩后的信息的字典.
        """
        self.to(x.device)  # 确保模块在正确的设备上
        # 1. 分离需要处理和不需要处理的部分
        ego_features = x[:, 0:1, :, :, :]  # 提取 (B, 1, D, H, W) 部分
        agent_features = x[:, 1:2, :, :, :]  # 提取另一部分

        B, _, D, H, W = agent_features.shape

        # 2. 对批次中的每个BEV特征进行压缩
        packed_messages = []
        for i in range(B):
            # 取出批次中的一个样本
            single_bev_feature = agent_features[i].squeeze(0)
            # 调用压缩函数
            packed_message = self.compress(single_bev_feature, target_comm_volume_log2)
            packed_messages.append(packed_message)

        # 3. 对批次中的每个压缩消息进行解压
        reconstructed_features_list = []
        for i in range(B):
            # 调用解压函数
            reconstructed_feature = self.decompress(packed_messages[i], H, W)
            reconstructed_features_list.append(reconstructed_feature)
        # 将解压后的特征列表重新堆叠成一个批次
        batch_reconstructed_features = torch.stack(reconstructed_features_list, dim=0).unsqueeze(1)

        # 4. 验证与通信量计算
        # 验证shape是否一致
        assert batch_reconstructed_features.shape == agent_features.shape
        # 计算实际产生的通信量
        actual_comm_volume = calculate_comm_volume(packed_messages[0], feature_dim=D)
        if (actual_comm_volume - target_comm_volume_log2 > 1e-2):
            print(f"  - 样本1的实际通信量 (log2 scale): {actual_comm_volume:.4f}")

        # 将处理过的和没处理过的部分拼接回原来的维度
        final_result = torch.cat([ego_features, batch_reconstructed_features], dim=1)

        return final_result


if __name__ == "__main__":
    B, N, D, H, W = 4, 2, 256, 48, 176
    x = torch.randn(B, N, D, H, W).cuda()
    compressor = HSUSCompressor(feature_dim=256, vq_config=None)
    y = compressor(x, 18.0)
    print(y.shape)
