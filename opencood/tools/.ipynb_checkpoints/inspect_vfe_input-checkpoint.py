# 文件名: inspect_vfe_input.py
import torch

# 加载我们捕获的、导致错误的输入数据
data_dict = torch.load("problematic_vfe_input.pt")

print("--- Inspecting problematic_vfe_input.pt ---")

# 提取Voxel相关的数据
voxel_features = data_dict['voxel_features']
voxel_coords = data_dict['voxel_coords']
voxel_num_points = data_dict['voxel_num_points']

# 打印基本信息
print(f"Shape of voxel_features: {voxel_features.shape}")
print(f"Shape of voxel_coords: {voxel_coords.shape}")
print(f"Shape of voxel_num_points: {voxel_num_points.shape}")
print("-" * 20)

# 关键检查：统计有多少个Voxel是空的
total_pillars = voxel_num_points.shape[0]
empty_pillars = (voxel_num_points == 0).sum().item()

print(f"Total number of pillars (voxels): {total_pillars}")
print(f"Number of pillars with ZERO points: {empty_pillars}")

if empty_pillars > 0:
    print("\n[CONCLUSION]: Found empty pillars! This is the likely cause of the NaN.")
else:
    print("\n[CONCLUSION]: No empty pillars found. The issue might be more subtle.")