"""
Dataset class for early fusion
"""
import random
import math
from collections import OrderedDict

import numpy as np
import torch
from torch.utils.data import DataLoader

import opencood.data_utils.datasets
import opencood.data_utils.post_processor as post_processor
from opencood.utils import box_utils
from opencood.data_utils.datasets import basedataset
from opencood.data_utils.pre_processor import build_preprocessor
from opencood.hypes_yaml.yaml_utils import load_yaml
from opencood.utils.pcd_utils import \
    mask_points_by_range, mask_ego_points, shuffle_points, \
    downsample_lidar_minimum
from opencood.utils.transformation_utils import dist_two_pose
from opencood.data_utils.augmentor.data_augmentor import DataAugmentor
from scipy.spatial.transform import Rotation as R


def create_ego_motion_gt(pose_t, pose_t_minus_1, bev_shape, cav_lidar_range):
    """
    根据连续两帧的自车位姿，生成伪真值运动场。
    """
    # bev_shape: (H, W) e.g. (96, 352)
    # cav_lidar_range: [min_x, min_y, min_z, max_x, max_y, max_z]
    H, W = bev_shape
    # 计算每个像素代表的物理尺寸
    voxel_size_x = (cav_lidar_range[3] - cav_lidar_range[0]) / W
    voxel_size_y = (cav_lidar_range[4] - cav_lidar_range[1]) / H

    # 1. 创建一个代表BEV空间所有像素物理坐标的网格 (H, W, 2)
    # y_coords 从 max_y 到 min_y, x_coords 从 min_x 到 max_x
    y_coords = torch.linspace(cav_lidar_range[4] - voxel_size_y / 2, cav_lidar_range[1] + voxel_size_y / 2, H)
    x_coords = torch.linspace(cav_lidar_range[0] + voxel_size_x / 2, cav_lidar_range[3] - voxel_size_x / 2, W)
    grid_y, grid_x = torch.meshgrid(y_coords, x_coords, indexing='ij')
    grid_xy = torch.stack([grid_x, grid_y], dim=-1)  # (H, W, 2)

    # 2. 计算从 t-1 坐标系到 t 坐标系的变换矩阵 T
    # T = inv(pose_t) @ pose_t_minus_1
    T = torch.inverse(torch.from_numpy(pose_t).float()) @ torch.from_numpy(pose_t_minus_1).float()

    # 3. 将网格上的所有点，通过 T 变换到它们在 t-1 时刻的坐标
    grid_xy_flat = grid_xy.view(-1, 2)
    grid_xyz_flat = torch.cat([grid_xy_flat, torch.ones(grid_xy_flat.shape[0], 1)],
                              dim=-1)  # (H*W, 3) -> (H*W, 4) for projection
    grid_xyz_homo = torch.cat([grid_xyz_flat[:, :2], torch.zeros(grid_xyz_flat.shape[0], 1), grid_xyz_flat[:, 2:]],
                              dim=-1)

    # 只使用T的2D部分进行变换
    grid_at_t_minus_1 = grid_xyz_homo @ T.T
    grid_at_t_minus_1 = grid_at_t_minus_1[:, :2].view(H, W, 2)

    # 4. 真值运动场 = 原始物理坐标 - 变换后的物理坐标
    motion_gt_physical = grid_xy - grid_at_t_minus_1  # (H, W, 2) in meters

    # 5. 将物理位移转换为像素位移
    motion_gt_pixels_x = motion_gt_physical[..., 0] / voxel_size_x
    motion_gt_pixels_y = motion_gt_physical[..., 1] / voxel_size_y

    # 注意: BEV图的y轴和图像坐标的y轴可能相反, 这里假设y向上为正
    motion_gt_pixels = torch.stack([motion_gt_pixels_x, -motion_gt_pixels_y], dim=-1)  # (H, W, 2)

    return motion_gt_pixels.permute(2, 0, 1)  # (2, H, W)


class MineDataset(basedataset.BaseDataset):
    def __init__(self, params, visualize, train=True, isSim=False):
        super(MineDataset, self). \
            __init__(params, visualize, train, isSim)
        self.pre_processor = build_preprocessor(params['preprocess'],
                                                train)
        self.post_processor = post_processor.build_postprocessor(
            params['postprocess'],
            train)

        # augmenter related
        self.augment_config = params['data_augment']
        self.data_augmentor = DataAugmentor(params['data_augment'],
                                            train,
                                            intermediate=True)
        # 从配置文件中读取新模块的参数
        model_args = self.params.get('model', {}).get('args', {})
        corrector_params = model_args.get('feature_corrector', {})
        self.use_temporal = corrector_params.get('enabled', False)  # 是否启用时序模块的总开关
        # 【修改】确保即使不使用时序模块，num_history_frames 至少为1
        self.num_history_frames = corrector_params.get('num_history_frames', 1) if self.use_temporal else 1

        # 随机延迟设置
        self.delay_params = self.params.get('delay_setting', {})
        self.delay_enabled = self.delay_params.get('enabled', False)

        if self.delay_enabled:
            self.lidar_freq = self.delay_params.get('lidar_frequency', 10)
            self.frame_interval_ms = 1000.0 / self.lidar_freq
            if self.train:
                self.use_random_delay = self.delay_params.get('train_random_delay', False)
                self.delay_range_ms = self.delay_params.get('train_delay_range_ms', [0, 0])
                self.ego_delay_enabled = self.delay_params.get('train_ego_delay_enabled', False)
            else:
                self.use_random_delay = False
                self.fixed_delay_ms = self.delay_params.get('test_fixed_delay_ms', 0)
                self.ego_delay_enabled = self.delay_params.get('test_ego_delay_enabled', False)

    # 随机生成每个样本的时间延迟
    def time_delay_calculation(self, ego_flag):
        if not self.delay_enabled or (ego_flag and not self.ego_delay_enabled):
            return 0

        delay_ms = 0
        if self.train:
            if self.use_random_delay:
                delay_ms = np.random.uniform(self.delay_range_ms[0], self.delay_range_ms[1])
        else:
            delay_ms = self.fixed_delay_ms

        delay_frames = int(round(delay_ms / self.frame_interval_ms))
        return delay_frames

    def generate_augment(self):
        flip = [None, None, None]
        noise_rotation = None
        noise_scale = None

        for aug_ele in self.augment_config:
            # for intermediate fusion only
            if 'random_world_rotation' in aug_ele['NAME']:
                rot_range = \
                    aug_ele['WORLD_ROT_ANGLE']
                if not isinstance(rot_range, list):
                    rot_range = [-rot_range, rot_range]
                noise_rotation = np.random.uniform(rot_range[0],
                                                   rot_range[1])

            if 'random_world_flip' in aug_ele['NAME']:
                for i, cur_axis in enumerate(aug_ele['ALONG_AXIS_LIST']):
                    enable = np.random.choice([False, True], replace=False,
                                              p=[0.5, 0.5])
                    flip[i] = enable

            if 'random_world_scaling' in aug_ele['NAME']:
                scale_range = \
                    aug_ele['WORLD_SCALE_RANGE']
                noise_scale = \
                    np.random.uniform(scale_range[0], scale_range[1])

        return flip, noise_rotation, noise_scale

    def __getitem__(self, idx):
        # 1. & 2. 获取基础数据和增强参数
        base_data_dict = self.retrieve_base_data(idx, cur_ego_pose_flag=True)
        processed_data_dict = OrderedDict()
        processed_data_dict['ego'] = {}
        flip, noise_rotation, noise_scale = self.generate_augment()

        # 3. 寻找Ego车辆
        ego_id = -1
        ego_lidar_pose = []
        for cav_id, cav_content in base_data_dict.items():
            if cav_content['ego']:
                ego_id = cav_id
                ego_lidar_pose = cav_content['params']['lidar_pose']
                break
        assert ego_id != -1

        ego_origin_lidar = base_data_dict[ego_id]['lidar_np'].copy()

        # a. b. c. 计算伪真值运动场 (motion_gt) 的逻辑
        ego_pose_t = ego_lidar_pose
        prev_idx = max(0, idx - 1)
        prev_base_data_dict = self.retrieve_base_data(prev_idx)
        prev_ego_id = -1
        for prev_cav_id, prev_cav_content in prev_base_data_dict.items():
            if prev_cav_content['ego']:
                prev_ego_id = prev_cav_id
                break
        if prev_ego_id != -1 and prev_ego_id in prev_base_data_dict:
            ego_pose_t_minus_1 = prev_base_data_dict[prev_ego_id]['params']['lidar_pose']
        else:
            ego_pose_t_minus_1 = ego_pose_t
        cav_lidar_range = self.params['preprocess']['cav_lidar_range']
        voxel_size_cfg = self.params['preprocess']['args']['voxel_size']
        bev_shape = (
            int((cav_lidar_range[4] - cav_lidar_range[1]) / voxel_size_cfg[1]),
            int((cav_lidar_range[3] - cav_lidar_range[0]) / voxel_size_cfg[0])
        )
        motion_gt = create_ego_motion_gt(ego_pose_t, ego_pose_t_minus_1, bev_shape, cav_lidar_range)

        # 4. 初始化所有列表
        pairwise_t_matrix = self.get_pairwise_transformation(base_data_dict, self.max_cav)
        processed_features_list = []
        object_stack, object_id_stack = [], []
        velocity, infra, spatial_correction_matrix = [], [], []
        delays_total_list = []
        delays_per_frame_list = []
        full_feature_sequence_list = []
        ego_object_stack, ego_object_id_stack = [], []
        selected_cav_id = -1
        gt_lidar_voxel_list = []
        # 【新增】为几何变换矩阵初始化列表
        ego_motion_matrix_list = []

        # 5. 主循环
        for i, (cav_id, selected_cav_base) in enumerate(base_data_dict.items()):
            distance = dist_two_pose(selected_cav_base['params']['lidar_pose'], ego_lidar_pose)
            if distance > opencood.data_utils.datasets.COM_RANGE:
                continue

            current_cav_base = selected_cav_base
            current_cav_base.update({'flip': flip, 'noise_rotation': noise_rotation, 'noise_scale': noise_scale})
            current_processed, void_lidar = self.get_item_single_car(current_cav_base, ego_lidar_pose)
            if void_lidar:
                continue

            # --- 时序数据处理核心区域 ---
            single_cav_feature_sequence = []
            single_cav_timedelay_sequence = []
            # 【新增】为单车的几何变换矩阵序列初始化列表
            single_cav_ego_motion_matrices = []

            if self.use_temporal and self.num_history_frames > 1:
                num_history_to_fetch = self.num_history_frames - 1
                historical_indices = self._find_historical_indices(idx, cav_id, num_history_to_fetch)

                for hist_idx in historical_indices:
                    hist_base_data_dict = self.retrieve_base_data(hist_idx)
                    hist_cav_base = hist_base_data_dict.get(cav_id)
                    if hist_cav_base:
                        single_cav_timedelay_sequence.append(hist_cav_base['time_delay'])
                        # 【新增】计算历史帧到当前Ego的变换矩阵
                        # T_ego_t__world = inv(ego_lidar_pose)
                        # T_world__cav_t-k = hist_cav_base['params']['lidar_pose']
                        # T_ego_t__cav_t-k = T_ego_t__world @ T_world__cav_t-k
                        ego_motion_matrix = \
                            np.linalg.inv(ego_lidar_pose) @ hist_cav_base['params']['lidar_pose']
                        single_cav_ego_motion_matrices.append(ego_motion_matrix)
                        hist_cav_base.update(
                            {'flip': flip, 'noise_rotation': noise_rotation, 'noise_scale': noise_scale})
                        hist_processed, hist_void = self.get_item_single_car(hist_cav_base, ego_lidar_pose)
                        single_cav_feature_sequence.append(
                            hist_processed['processed_features'] if not hist_void else current_processed[
                                'processed_features'])
                    else:
                        single_cav_timedelay_sequence.append(current_cav_base['time_delay'])
                        single_cav_feature_sequence.append(current_processed['processed_features'])

            # 将当前帧的变换矩阵（单位矩阵）加入序列
            single_cav_feature_sequence.append(current_processed['processed_features'])
            single_cav_timedelay_sequence.append(current_cav_base['time_delay'])
            # 当前帧相对于自己，变换是单位矩阵
            single_cav_ego_motion_matrices.append(np.identity(4))

            # --- 为补偿损失准备真值(GT)数据 ---
            if ego_id in base_data_dict:
                gt_ego_cav_base = base_data_dict[ego_id]
                gt_lidar_np = gt_ego_cav_base['lidar_np'].copy()
                gt_lidar_np[:, :3] = \
                    box_utils.project_points_by_matrix_torch(gt_lidar_np[:, :3],
                                                             gt_ego_cav_base['params']['transformation_matrix'])
                gt_processed_lidar = self.pre_processor.preprocess(gt_lidar_np)
                gt_lidar_voxel_list.append(gt_processed_lidar)
            else:
                gt_lidar_voxel_list.append(self.pre_processor.preprocess(np.zeros((1, 4))))

            delays_total_list.append(single_cav_timedelay_sequence[-1])
            timedelays_np = np.array(single_cav_timedelay_sequence)
            deltas = -np.diff(timedelays_np)
            delays_per_frame_np = np.insert(deltas, 0, 0.0)
            delays_per_frame_list.append(delays_per_frame_np)

            full_feature_sequence_list.append(single_cav_feature_sequence)
            # 【新增】将单车矩阵序列加入总列表
            ego_motion_matrix_list.append(single_cav_ego_motion_matrices)
            processed_features_list.append(current_processed['processed_features'])
            object_stack.append(current_processed['object_bbx_center'])
            object_id_stack += current_processed['object_ids']
            velocity.append(current_processed['velocity'])
            spatial_correction_matrix.append(selected_cav_base['params']['spatial_correction_matrix'])
            infra.append(1 if int(cav_id) < 0 else 0)

            if selected_cav_base['ego']:
                ego_object_stack.append(current_processed['object_bbx_center'])
                ego_object_id_stack += current_processed['object_ids']
                selected_cav_id = i

        # 6. 后处理与填充
        processed_data_dict['ego']['full_feature_sequences'] = full_feature_sequence_list
        if not object_stack:
            return None

        # 【核心修正】在这里将 numpy 转换为 tensor
        if gt_lidar_voxel_list:
            # v 是 numpy array，先转成 tensor 再调用 zeros_like
            padding_gt_voxel = {k: torch.zeros_like(torch.from_numpy(v)) for k, v in gt_lidar_voxel_list[0].items()}
        else:
            padding_gt_voxel_np = self.pre_processor.preprocess(np.zeros((1, 4)))
            # 同样需要转换
            padding_gt_voxel = {k: torch.zeros_like(torch.from_numpy(v)) for k, v in padding_gt_voxel_np.items()}
        gt_lidar_voxel_list += (self.max_cav - len(gt_lidar_voxel_list)) * [padding_gt_voxel]

        unique_indices = [object_id_stack.index(x) for x in set(object_id_stack)]
        object_stack = np.vstack(object_stack)
        object_stack = object_stack[unique_indices]
        object_bbx_center = np.zeros((self.params['postprocess']['max_num'], 7))
        mask = np.zeros(self.params['postprocess']['max_num'])
        object_bbx_center[:object_stack.shape[0], :] = object_stack
        mask[:object_stack.shape[0]] = 1

        ego_unique_indices = [ego_object_id_stack.index(x) for x in set(ego_object_id_stack)]
        ego_object_stack = np.vstack(ego_object_stack)
        ego_object_stack = ego_object_stack[ego_unique_indices]
        ego_object_bbx_center = np.zeros((self.params['postprocess']['max_num'], 7))
        ego_mask = np.zeros(self.params['postprocess']['max_num'])
        ego_object_bbx_center[:ego_object_stack.shape[0], :] = ego_object_stack
        ego_mask[:ego_object_stack.shape[0]] = 1

        cav_num = len(processed_features_list)
        merged_feature_dict = self.merge_features_to_dict(processed_features_list)
        anchor_box = self.post_processor.generate_anchor_box()
        label_dict = self.post_processor.generate_label(gt_box_center=object_bbx_center, anchors=anchor_box, mask=mask)
        ego_label_dict = self.post_processor.generate_label(gt_box_center=ego_object_bbx_center, anchors=anchor_box,
                                                            mask=ego_mask)

        velocity += (self.max_cav - len(velocity)) * [0.]
        infra += (self.max_cav - len(infra)) * [0.]
        delays_total_list += (self.max_cav - len(delays_total_list)) * [0.]
        padding_per_frame = np.zeros(self.num_history_frames)
        delays_per_frame_list += (self.max_cav - len(delays_per_frame_list)) * [padding_per_frame]
        delays_total_np = np.array(delays_total_list)
        delays_per_frame_np = np.stack(delays_per_frame_list, axis=0)

        spatial_correction_matrix = np.stack(spatial_correction_matrix)
        padding_eye = np.tile(np.eye(4)[None], (self.max_cav - len(spatial_correction_matrix), 1, 1))
        spatial_correction_matrix = np.concatenate([spatial_correction_matrix, padding_eye], axis=0)

        # 【新增】对几何变换矩阵列表进行填充
        padding_ego_motion_matrix = [np.identity(4)] * self.num_history_frames
        ego_motion_matrix_list += (self.max_cav - len(ego_motion_matrix_list)) * [padding_ego_motion_matrix]
        ego_motion_matrix_np = np.array(ego_motion_matrix_list)

        # 7. 更新最终字典
        processed_data_dict['ego'].update({
            'object_bbx_center': object_bbx_center, 'object_bbx_mask': mask,
            'object_ids': [object_id_stack[i] for i in unique_indices], 'anchor_box': anchor_box,
            'ego_object_bbx_center': ego_object_bbx_center, 'ego_object_bbx_mask': ego_mask,
            'ego_object_ids': [ego_object_id_stack[i] for i in ego_unique_indices],
            'ego_label_dict': ego_label_dict, 'selected_cav_id': selected_cav_id,
            'processed_lidar': merged_feature_dict, 'label_dict': label_dict,
            'cav_num': cav_num, 'velocity': velocity, 'infra': infra,
            'spatial_correction_matrix': spatial_correction_matrix,
            'pairwise_t_matrix': pairwise_t_matrix, 'motion_gt': motion_gt,
            'delays_total': delays_total_np, 'delays_per_frame': delays_per_frame_np,
            'origin_lidar': ego_origin_lidar,
            'ground_truth_voxels': gt_lidar_voxel_list,
            # 【新增】将准备好的几何变换矩阵加入返回字典
            'ego_motion_matrices': ego_motion_matrix_np
        })

        return processed_data_dict

    def get_item_single_car(self, selected_cav_base, ego_pose):
        """
        Project the lidar and bbx to ego space first, and then do clipping.

        Parameters
        ----------
        selected_cav_base : dict
            The dictionary contains a single CAV's raw information.
        ego_pose : list
            The ego vehicle lidar pose under world coordinate.

        Returns
        -------
        selected_cav_processed : dict
            The dictionary contains the cav's processed information.
        """
        selected_cav_processed = {}

        # calculate the transformation matrix
        transformation_matrix = \
            selected_cav_base['params']['transformation_matrix']

        # retrieve objects under ego coordinates
        object_bbx_center, object_bbx_mask, object_ids = \
            self.post_processor.generate_object_center([selected_cav_base],
                                                       transformation_matrix if not self.isSim else ego_pose)

        # filter lidar
        lidar_np = selected_cav_base['lidar_np']
        lidar_np = shuffle_points(lidar_np)
        # remove points that hit itself
        lidar_np = mask_ego_points(lidar_np)
        # project the lidar to ego space
        lidar_np[:, :3] = \
            box_utils.project_points_by_matrix_torch(lidar_np[:, :3],
                                                     transformation_matrix)
        # data augmentation
        lidar_np, object_bbx_center, object_bbx_mask = \
            self.augment(lidar_np, object_bbx_center, object_bbx_mask,
                         selected_cav_base['flip'],
                         selected_cav_base['noise_rotation'],
                         selected_cav_base['noise_scale'])
        lidar_np = mask_points_by_range(lidar_np,
                                        self.params['preprocess'][
                                            'cav_lidar_range'])
        # Check if filtered LiDAR points are not void
        void_lidar = True if lidar_np.shape[0] < 1 else False

        # filter out the augmented bbx that is out of range
        object_bbx_center_valid = object_bbx_center[object_bbx_mask == 1]
        object_bbx_center_valid, range_mask = \
            box_utils.mask_boxes_outside_range_numpy(object_bbx_center_valid,
                                                     self.params['preprocess'][
                                                         'cav_lidar_range'],
                                                     self.params['postprocess'][
                                                         'order'])
        object_ids = [int(x) for x in list(np.array(object_ids)[range_mask])]
        processed_lidar = self.pre_processor.preprocess(lidar_np)

        # velocity
        velocity = selected_cav_base['params']['ego_speed']
        # normalize veloccity by average speed 30 km/h
        velocity = velocity / 30

        selected_cav_processed.update(
            {'object_bbx_center': object_bbx_center_valid,
             'object_ids': object_ids,
             'projected_lidar': lidar_np,
             'processed_features': processed_lidar,
             'velocity': velocity})

        return selected_cav_processed, void_lidar

    @staticmethod
    def merge_features_to_dict(processed_feature_list):
        """
        Merge the preprocessed features from different cavs to the same
        dictionary.

        Parameters
        ----------
        processed_feature_list : list
            A list of dictionary containing all processed features from
            different cavs.

        Returns
        -------
        merged_feature_dict: dict
            key: feature names, value: list of features.
        """

        merged_feature_dict = OrderedDict()

        for i in range(len(processed_feature_list)):
            for feature_name, feature in processed_feature_list[i].items():
                if feature_name not in merged_feature_dict:
                    merged_feature_dict[feature_name] = []
                if isinstance(feature, list):
                    merged_feature_dict[feature_name] += feature
                else:
                    merged_feature_dict[feature_name].append(feature)

        return merged_feature_dict

    def collate_batch_train(self, batch):
        batch = [data for data in batch if data is not None]
        if not batch:
            return None

        output_dict = {'ego': {}}
        ego_dicts = [d['ego'] for d in batch]

        object_bbx_center = torch.from_numpy(np.array([d['object_bbx_center'] for d in ego_dicts]))
        object_bbx_mask = torch.from_numpy(np.array([d['object_bbx_mask'] for d in ego_dicts]))
        ego_object_bbx_center = torch.from_numpy(np.array([d['ego_object_bbx_center'] for d in ego_dicts]))
        ego_object_bbx_mask = torch.from_numpy(np.array([d['ego_object_bbx_mask'] for d in ego_dicts]))

        processed_lidar_list = [d['processed_lidar'] for d in ego_dicts]
        merged_feature_dict = self.merge_features_to_dict(processed_lidar_list)
        processed_lidar_torch_dict = self.pre_processor.collate_batch(merged_feature_dict)

        record_len = torch.from_numpy(np.array([d['cav_num'] for d in ego_dicts], dtype=int))
        selected_cav_id_list = torch.from_numpy(np.array([d['selected_cav_id'] for d in ego_dicts], dtype=int))

        label_dict_list = [d['label_dict'] for d in ego_dicts]
        label_torch_dict = self.post_processor.collate_batch(label_dict_list)
        ego_label_dict_list = [d['ego_label_dict'] for d in ego_dicts]
        ego_label_torch_dict = self.post_processor.collate_batch(ego_label_dict_list)

        pairwise_t_matrix = torch.from_numpy(np.array([d['pairwise_t_matrix'] for d in ego_dicts]))
        velocity = torch.from_numpy(np.array([d['velocity'] for d in ego_dicts]))
        infra = torch.from_numpy(np.array([d['infra'] for d in ego_dicts]))
        spatial_correction_matrix = torch.from_numpy(np.array([d['spatial_correction_matrix'] for d in ego_dicts]))

        motion_gt_list = [d['motion_gt'] for d in ego_dicts if 'motion_gt' in d]

        delays_total = torch.from_numpy(np.array([d['delays_total'] for d in ego_dicts])).float()
        delays_per_frame = torch.from_numpy(np.array([d['delays_per_frame'] for d in ego_dicts])).float()

        prior_encoding = torch.stack([velocity, delays_total, infra], dim=-1).float()

        full_sequence_lidar_torch_dict = {}
        if self.use_temporal and 'full_feature_sequences' in ego_dicts[0]:
            historical_sequences_list = [d['full_feature_sequences'] for d in ego_dicts]
            merged_historical_features = [frame_feature for batch_item in historical_sequences_list for cav_sequence in
                                          batch_item for frame_feature in cav_sequence]
            if merged_historical_features:
                full_sequence_lidar_torch_dict = self.pre_processor.collate_batch(merged_historical_features)

        # 处理真值Voxel数据
        ground_truth_voxels_list = [d['ground_truth_voxels'] for d in ego_dicts]
        # 展平 B x max_cav -> (B * max_cav)
        merged_gt_voxels = [item for sublist in ground_truth_voxels_list for item in sublist]
        gt_voxels_torch_dict = self.pre_processor.collate_batch(merged_gt_voxels)

        # 【新增】处理我们新增的几何变换矩阵
        ego_motion_matrices = torch.from_numpy(np.array([d['ego']['ego_motion_matrices'] for d in batch])).float()

        output_dict['ego'].update({
            'object_bbx_center': object_bbx_center,
            'object_bbx_mask': object_bbx_mask,
            'processed_lidar': processed_lidar_torch_dict,
            'record_len': record_len,
            'label_dict': label_torch_dict,
            'ego_object_bbx_center': ego_object_bbx_center,
            'ego_object_bbx_mask': ego_object_bbx_mask,
            'ego_label_dict': ego_label_torch_dict,
            'selected_cav_id_list': selected_cav_id_list,
            'prior_encoding': prior_encoding,
            'spatial_correction_matrix': spatial_correction_matrix,
            'pairwise_t_matrix': pairwise_t_matrix,
            'batch_size': len(batch),
            'full_sequence_lidar': full_sequence_lidar_torch_dict,
            'motion_gt': torch.stack(motion_gt_list, dim=0) if motion_gt_list else torch.empty(0),
            'delays_total': delays_total,
            'delays_per_frame': delays_per_frame,
            'ground_truth_voxels': gt_voxels_torch_dict,
            # 【新增】添加打包好的矩阵
            'ego_motion_matrices': ego_motion_matrices
        })

        if not self.train:
            output_dict['ego']['object_ids'] = ego_dicts[0]['object_ids']
            output_dict['ego']['ego_object_ids'] = ego_dicts[0]['ego_object_ids']

        return output_dict

    def collate_batch_test(self, batch):
        """
        为验证/测试阶段定制的collate_fn。
        """
        assert len(batch) <= 1, "Batch size 1 is required during testing!"
        if not batch or batch[0] is None:
            return None

        output_dict = self.collate_batch_train(batch)
        if output_dict is None:
            return None

        ego_dict = batch[0]['ego']

        if 'anchor_box' in ego_dict and ego_dict['anchor_box'] is not None:
            output_dict['ego'].update({'anchor_box':
                                           torch.from_numpy(np.array(ego_dict['anchor_box']))})

        transformation_matrix_torch = torch.from_numpy(np.identity(4)).float()
        output_dict['ego'].update({'transformation_matrix':
                                       transformation_matrix_torch})

        if 'object_ids' in ego_dict:
            output_dict['ego']['object_ids'] = ego_dict['object_ids']

        # 【修改】将 'origin_lidar' 打包到最终的批次数据中
        if 'origin_lidar' in ego_dict:
            # origin_lidar 是一个 numpy 数组，我们把它放入一个列表
            origin_lidar = [torch.from_numpy(ego_dict['origin_lidar'])]
            output_dict['ego'].update({'origin_lidar': origin_lidar})

        return output_dict


    def post_process(self, data_dict, output_dict):
        """
        Process the outputs of the model to 2D/3D bounding box.

        Parameters
        ----------
        data_dict : dict
            The dictionary containing the origin input data of model.

        output_dict :dict
            The dictionary containing the output of the model.

        Returns
        -------
        pred_box_tensor : torch.Tensor
            The tensor of prediction bounding box after NMS.
        gt_box_tensor : torch.Tensor
            The tensor of gt bounding box.
        """
        pred_box_tensor, pred_score = \
            self.post_processor.post_process(data_dict, output_dict)
        gt_box_tensor = self.post_processor.generate_gt_bbx(data_dict)

        return pred_box_tensor, pred_score, gt_box_tensor

    def get_pairwise_transformation(self, base_data_dict, max_cav):
        """
        Get pair-wise transformation matrix accross different agents.

        Parameters
        ----------
        base_data_dict : dict
            Key : cav id, item: transformation matrix to ego, lidar points.

        max_cav : int
            The maximum number of cav, default 5

        Return
        ------
        pairwise_t_matrix : np.array
            The pairwise transformation matrix across each cav.
            shape: (L, L, 4, 4)
        """
        pairwise_t_matrix = np.zeros((max_cav, max_cav, 4, 4))
        pairwise_t_matrix[:, :] = np.identity(4)

        return pairwise_t_matrix

    def _find_historical_indices(self, current_idx, cav_id, num_history_to_fetch):
        """
        【BaseDataset 定制版】一个辅助函数，根据当前帧的索引，为指定的cav_id查找历史帧的索引。
        这个版本是专门为 BaseDataset 的 self.scenario_database 和 self.len_record 结构设计的。
        """
        # 1. 首先，将当前的扁平索引idx，转换为场景索引和时间戳索引
        scenario_index = 0
        for i, ele in enumerate(self.len_record):
            if current_idx < ele:
                scenario_index = i
                break

        timestamp_index = current_idx if scenario_index == 0 else current_idx - self.len_record[scenario_index - 1]

        # 2. 安全检查：确保当前场景和车辆ID存在
        if scenario_index not in self.scenario_database or \
                cav_id not in self.scenario_database[scenario_index]:
            # 如果不存在，说明数据有问题，返回用当前帧填充的结果
            return [current_idx] * num_history_to_fetch

        # 3. 获取该车辆在该场景下的所有时间戳列表
        cav_timestamps = list(self.scenario_database[scenario_index][cav_id].keys())

        # 4. 找到历史帧的时间戳索引
        # 我们需要从当前时间戳索引向前找 num_history_to_fetch 个
        start_index = max(0, timestamp_index - num_history_to_fetch)
        historical_timestamp_indices = list(range(start_index, timestamp_index))

        # 5. 将历史时间戳索引，转换回数据集的全局扁平索引
        historical_global_indices = []
        # 获取当前场景的起始全局索引
        scenario_start_global_idx = 0 if scenario_index == 0 else self.len_record[scenario_index - 1]

        for hist_ts_idx in historical_timestamp_indices:
            global_idx = scenario_start_global_idx + hist_ts_idx
            historical_global_indices.append(global_idx)

        # 6. 处理边界情况：如果历史帧不足
        if len(historical_global_indices) < num_history_to_fetch:
            padding_count = num_history_to_fetch - len(historical_global_indices)
            if historical_global_indices:  # 如果至少有一帧
                historical_global_indices = [historical_global_indices[0]] * padding_count + historical_global_indices
            else:  # 如果一帧都没有
                historical_global_indices = [current_idx] * padding_count

        return historical_global_indices


if __name__ == '__main__':
    params = load_yaml('./opencood/hypes_yaml/point_pillar_transformer.yaml')

    opencda_dataset = MineDataset3(params,
                                  train=True,
                                  visualize=True)
    data_loader = DataLoader(opencda_dataset, batch_size=2, num_workers=10,
                             collate_fn=opencda_dataset.collate_batch_train,
                             shuffle=False,
                             pin_memory=False)
    import time

    t1 = time.time()
    for j, batch_data in enumerate(data_loader):
        print(f'{j} -- time: {time.time() - t1}')
