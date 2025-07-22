import numpy as np
import open3d as o3d
from tools.pickle_tools import *
from tools.pointcloud import *

file_path = "/home/ls/GA-SLAM_copy/loop_trans.txt"
uav_pcd_dir = '/home/ls/data/uav-c35/'
omni_pcd_dir = '/home/ls/data/omni-c35-d-p1/'
with open(file_path, 'r') as file:
    lines = file.readlines()
    for i in range(0, len(lines), 5):
        # 获取节点索引（第一行的第二个数字）
        src_geneous = lines[i].split()[0]
        src_node_index = lines[i].split()[1]
        ref_geneous = lines[i].split()[2]
        ref_node_index = lines[i].split()[3]

        # 读取4x4矩阵的4行
        matrix = []
        for j in range(1, 5):
            row = list(map(float, lines[i + j].split()))
            matrix.append(row)
        tran = np.array(matrix)

        if src_geneous == 'A':
            pcd_file = uav_pcd_dir + src_node_index + '_c_dense.pcd'
            src_pcd = o3d.io.read_point_cloud(pcd_file)
            pf_file = uav_pcd_dir + src_node_index + '_c_dense_pf.pickle'
            src_pf = read_pickle(pf_file)
        else:
            pcd_file = omni_pcd_dir + src_node_index + '_b_dense.pcd'
            src_pcd = o3d.io.read_point_cloud(pcd_file)
            pf_file = omni_pcd_dir + src_node_index + '_b_dense_pf.pickle'
            src_pf = read_pickle(pf_file)

        if ref_geneous == 'A':
            pcd_file = uav_pcd_dir + ref_node_index + '_c_dense.pcd'
            ref_pcd = o3d.io.read_point_cloud(pcd_file)
            pf_file = uav_pcd_dir + ref_node_index + '_c_dense_pf.pickle'
            ref_pf = read_pickle(pf_file)
        else:
            pcd_file = omni_pcd_dir + ref_node_index + '_b_pc.pcd'
            ref_pcd = o3d.io.read_point_cloud(pcd_file)
            pf_file = omni_pcd_dir + ref_node_index + '_b_dense_pf.pickle'
            ref_pf = read_pickle(pf_file)
        ransac_max_dis = 3
        # ransac_result1 = o3d.pipelines.registration.registration_ransac_based_on_feature_matching(
        #     src_pcd,
        #     ref_pcd,
        #     make_open3d_feature_from_numpy(src_pf),
        #     make_open3d_feature_from_numpy(ref_pf),
        #     False, ransac_max_dis,
        #     o3d.pipelines.registration.TransformationEstimationPointToPoint(), 3, [
        #         o3d.pipelines.registration.CorrespondenceCheckerBasedOnDistance(ransac_max_dis)
        #     ], o3d.pipelines.registration.RANSACConvergenceCriteria(1000, 0.99)
        # )
        # trans_est1 = ransac_result1.transformation
        # ransac_result2 = o3d.pipelines.registration.registration_generalized_icp(
        #     source=src_pcd, target=ref_pcd,
        #     init=trans_est1,
        #     max_correspondence_distance=0.8,
        #     # max_correspondence_distance=self.config.feature_voxel_size * 1.3,
        #     estimation_method=o3d.pipelines.registration.TransformationEstimationForGeneralizedICP(),
        #     criteria=o3d.pipelines.registration.ICPConvergenceCriteria(max_iteration=300)
        # )
        # trans_est2 = ransac_result2.transformation
        # src_pcd.paint_uniform_color([0, 0, 1])
        # ref_pcd.paint_uniform_color([1, 0, 0])
        # src_pcd.transform(trans_est2)
        # dist = np.linalg.norm(trans_est2[:3, 3] - tran[:3, 3])
        # if dist > 3:
        #     print(f'warning: {lines[i]}, dist: {dist}')
        #     o3d.visualization.draw_geometries([src_pcd, ref_pcd],
        #                                       window_name="Registration1",
        #                                       width=3000, height=1200)
        print(f'warning: {lines[i]}')
        if src_geneous == 'A':
            src_scene_file = uav_pcd_dir + src_node_index + '_c_pc.pcd'
            src_scene_pcd = o3d.io.read_point_cloud(src_scene_file)
        else:
            src_scene_file = omni_pcd_dir + src_node_index + '_b_pc.pcd'
            src_scene_pcd = o3d.io.read_point_cloud(src_scene_file)
        if ref_geneous == 'A':
            ref_scene_file = uav_pcd_dir + ref_node_index + '_c_pc.pcd'
            ref_scene_pcd = o3d.io.read_point_cloud(ref_scene_file)
        else:
            ref_scene_file = omni_pcd_dir + ref_node_index + '_b_pc.pcd'
            ref_scene_pcd = o3d.io.read_point_cloud(ref_scene_file)
        src_scene_pcd.transform(tran)
        src_scene_pcd.paint_uniform_color([0, 0, 1])
        ref_scene_pcd.paint_uniform_color([1, 0, 0])
        o3d.visualization.draw_geometries([src_scene_pcd, ref_scene_pcd],
                                          window_name="Registration2",
                                          width=2000, height=1200)