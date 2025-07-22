import numpy as np
import open3d as o3d
from tools.pointcloud import *
from tools.pickle_tools import *

def print_np(a, logger=None):
    for a_ in a:
        print(f'{a_[0]:.3f}\t {a_[1]:.3f}\t {a_[2]:.3f}\t {a_[3]:.3f}')
def read_matrix(file_path):
    """从文件读取4x4矩阵"""
    with open(file_path, 'r') as file:
        matrix = []
        for line in file:
            row = list(map(float, line.split()))
            matrix.append(row)
        return np.array(matrix)
def read_odom_poses(data_dir, num, robotname):
    matrices = []
    for i in range(num):
        file = data_dir + str(i) + '_' + robotname + '_key_pose.txt'
        matrices.append(read_matrix(file))
    return matrices

def read_gtsam_poses(file_path):
    """读取文件中的N组4x4位姿矩阵"""
    matrices = []
    with open(file_path, 'r') as file:
        lines = file.readlines()
        for i in range(0, len(lines), 5):
            # 获取节点索引（第一行的第二个数字）
            geneous = lines[i].split()[0]
            node_index = int(lines[i].split()[1])
            print(f"{geneous}节点索引：{node_index}")

            # 读取4x4矩阵的4行
            matrix = []
            for j in range(1, 5):
                row = list(map(float, lines[i + j].split()))
                matrix.append(row)

            # 将4x4矩阵添加到列表中
            matrices.append((geneous, node_index, np.array(matrix)))
    return matrices
# 使用示例
file_path = "/home/ls/GA-SLAM_copy/poses/poses.txt"  # 替换为实际文件路径
uav_pcd_dir = '/home/ls/ga-test/k05/2/key/'
omni_pcd_dir = '/home/ls/ga-test/k05/1/key/' #
matrices_gtsam = read_gtsam_poses(file_path)
pcd_uav = o3d.geometry.PointCloud()
pcd_omni = o3d.geometry.PointCloud()
merged_point_cloud = o3d.geometry.PointCloud()
for geneous, node_index, matrix in matrices_gtsam:
    if geneous == 'A':
        file = uav_pcd_dir + str(node_index) + '_c_key_pc.pcd'
        pcd = o3d.io.read_point_cloud(file)
        pcd.transform(matrix)
        pcd_uav += pcd
    else:
        file = omni_pcd_dir + str(node_index) + '_b_key_pc.pcd'
        pcd = o3d.io.read_point_cloud(file)
        pcd.transform(matrix)
        pcd_omni += pcd
    # if node_index > 1000:
    #     break
# pcd_uav.voxel_down_sample(1.2)
# pcd_omni.voxel_down_sample(1.2)
pcd_uav.paint_uniform_color([0, 0, 1])
pcd_omni.paint_uniform_color([1, 0, 0])
merged_point_cloud = pcd_uav + pcd_omni

# o3d.io.write_point_cloud('/home/ls/merge_uav_copy.pcd', pcd_uav)
# o3d.io.write_point_cloud('/home/ls/merge_omni_copy.pcd', pcd_omni)
o3d.io.write_point_cloud('/home/ls/merge_ga-slam_k05.pcd', merged_point_cloud)
o3d.visualization.draw_geometries([merged_point_cloud],
                                      window_name="Point Cloud Registration",
                                      width=3000, height=1500)


uav_pcd_init = o3d.geometry.PointCloud()
omni_pcd_init = o3d.geometry.PointCloud()
matrices_odom = read_odom_poses(uav_pcd_dir, 1391, 'c')
for i in range(len(matrices_odom)):
    file = uav_pcd_dir + str(i) + '_c_key_pc.pcd'
    pcd = o3d.io.read_point_cloud(file)
    pcd.transform(matrices_odom[i])
    uav_pcd_init += pcd

matrices_odom = read_odom_poses(omni_pcd_dir, 1504, 'b')
for i in range(len(matrices_odom)):
    file = omni_pcd_dir + str(i) + '_b_key_pc.pcd'
    pcd = o3d.io.read_point_cloud(file)
    pcd.transform(matrices_odom[i])
    omni_pcd_init += pcd
# o3d.visualization.draw_geometries([merged_point_cloud],
#                                       window_name="Point Cloud Registration",
#                                       width=3000, height=1500)
uav_pcd_init.paint_uniform_color([0, 0, 1])
omni_pcd_init.paint_uniform_color([1, 0, 0])
o3d.io.write_point_cloud('/home/ls/k05-2-init.pcd', uav_pcd_init)
o3d.io.write_point_cloud('/home/ls/k05-1-init.pcd', omni_pcd_init)