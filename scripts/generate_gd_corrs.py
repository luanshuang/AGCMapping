#!/usr/bin/env python3
import rospy
import sys
import os
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
import torch
from sensor_msgs.msg import PointCloud2, PointField
import sensor_msgs.point_cloud2 as pc2
import std_msgs.msg
import numpy as np
import open3d as o3d
from models.lprmodel import LPRModel
from tools.pickle_tools import *
from tools.pointcloud import *
import time
import threading
from scipy.spatial import KDTree

use_ransac = False
corr_matrix_publisher = None
ransac_result_publisher = None
uav_pc_publisher = None
omni_pc_publisher = None
data_list_uav = []
gd_list_uav = []
data_list_omni = []
gd_list_omni = []
global_T = None
topk = 3
geneous_uav = 0
geneous_omni = 1
singleloop_th_ratio = 0.3
singleloop_begin_frame = 6
cross_loop_check_radis = 60
corrs_num_th = 50
ransac_max_corr_dist = 1.5
lprmodel_lock = threading.Lock()
uav_data_save_dir = '/home/ls/DATASET/data-zonghelou/uav-c35-s5/'
omni_data_save_dir = '/home/ls/DATASET/data-zonghelou/omni-c35-s5/'
def print_np(a):
    for a_ in a:
        print(f'{a_[0]:.3f}\t {a_[1]:.3f}\t {a_[2]:.3f}\t {a_[3]:.3f}')
def pairwise_distance(x: torch.Tensor, y: torch.Tensor, normalized: bool = False, channel_first: bool = False) -> torch.Tensor:
    r"""Pairwise distance of two (batched) point clouds.

    Args:
        x (Tensor): (*, N, C) or (*, C, N)
        y (Tensor): (*, M, C) or (*, C, M)
        normalized (bool=False): if the points are normalized, we have "x2 + y2 = 1", so "d2 = 2 - 2xy".
        channel_first (bool=False): if True, the points shape is (*, C, N).

    Returns:
        dist: torch.Tensor (*, N, M)
    """
    if channel_first:
        channel_dim = -2
        xy = torch.matmul(x.transpose(-1, -2), y)  # [(*, C, N) -> (*, N, C)] x (*, C, M)
    else:
        channel_dim = -1
        xy = torch.matmul(x, y.transpose(-1, -2))  # (*, N, C) x [(*, M, C) -> (*, C, M)]
    if normalized:
        sq_distances = 2.0 - 2.0 * xy
    else:
        x2 = torch.sum(x ** 2, dim=channel_dim).unsqueeze(-1)  # (*, N, C) or (*, C, N) -> (*, N) -> (*, N, 1)
        y2 = torch.sum(y ** 2, dim=channel_dim).unsqueeze(-2)  # (*, M, C) or (*, C, M) -> (*, M) -> (*, 1, M)
        sq_distances = x2 - 2 * xy + y2
    sq_distances = sq_distances.clamp(min=0.0)
    return sq_distances
def publish_pc(pc_publisher, sparse_pc, scene_idx):
    if torch.is_tensor(sparse_pc):
        sparse_pc = sparse_pc.numpy()
    sparse_pc_pub = np.vstack((sparse_pc, np.full((1,3), scene_idx, dtype=np.float32)))
    header = std_msgs.msg.Header()
    header.stamp = rospy.Time.now()
    header.frame_id = 'body'
    cloud_msg = pc2.create_cloud(header, [
        PointField('x', 0, PointField.FLOAT32, 1),
        PointField('y', 4, PointField.FLOAT32, 1),
        PointField('z', 8, PointField.FLOAT32, 1),
    ], sparse_pc_pub)
    pc_publisher.publish(cloud_msg)
def publish_corrs(corr_matrix, src_geneous, src_scene_idx, ref_geneous, ref_scene_idx):
    corr_matrix_pub = np.vstack((corr_matrix, np.pad(np.array([[src_geneous, src_scene_idx, ref_geneous, ref_scene_idx]]), ((0, 0), (0, 2)), mode='constant', constant_values=0)))
    header = std_msgs.msg.Header()
    header.stamp = rospy.Time.now()
    header.frame_id = 'body'
    corr_matrix_msg = pc2.create_cloud(header, [
        PointField(name='corr', offset=0, datatype=PointField.FLOAT32, count=6)
    ], corr_matrix_pub)
    corr_matrix_publisher.publish(corr_matrix_msg)
    #rospy.loginfo(f"{src_scene_idx} publish with {ref_scene_idx} corrs_matrix")
def publish_ransac_results(tran, src_geneous, src_scene_idx, ref_geneous, ref_scene_idx):
    tran_pub = np.vstack((tran, np.array([[src_geneous, src_scene_idx, ref_geneous, ref_scene_idx]])))
    header = std_msgs.msg.Header()
    header.stamp = rospy.Time.now()
    header.frame_id = 'body'
    tran_msg = pc2.create_cloud(header, [
        PointField(name='tran', offset=0, datatype=PointField.FLOAT32, count=4)
    ], tran_pub)
    ransac_result_publisher.publish(tran_msg)
    #rospy.loginfo(f"{src_scene_idx} publish with {ref_scene_idx} ransac_result")
def global_T_callback(tran_msg):
    points_tran = pc2.read_points(tran_msg, field_names=("tran"), skip_nans=True)
    global_T = np.array(list(points_tran)).astype(np.float32)
    # print('global_T:')
    # print_np(global_T)
def load_np_as_tensor(points_np):
    coords = torch.tensor(points_np, dtype=torch.float32).unsqueeze(0).cuda()
    feats = torch.ones((coords.shape[1], 1), dtype=torch.float32).unsqueeze(0).cuda()
    geneous = torch.ones(1, dtype=torch.int32).cuda() #0是地面，1是空中
    return {'coords':coords, 'feats':feats, 'geneous':geneous}
def find_corr_matrix(src_pc, src_pf, ref_pc, ref_pf, num_corrs = 3000,use_best_match = True):
    src_pc_t = torch.from_numpy(src_pc)
    src_pf_t = torch.from_numpy(src_pf)
    ref_pc_t = torch.from_numpy(ref_pc)
    ref_pf_t = torch.from_numpy(ref_pf)


    scores = torch.matmul(src_pf_t, ref_pf_t.T)

    if use_best_match:
        best_matches_src = torch.argmax(scores, dim=1)
        best_matches_ref = torch.argmax(scores, dim=0)
        # 使用布尔索引确定对称匹配
        matches = (best_matches_ref[best_matches_src] == torch.arange(src_pc_t.shape[0]))
        # 通过布尔索引提取符合条件的点
        corr_matrix_np = torch.cat((src_pc_t[matches], ref_pc_t[best_matches_src[matches]]), dim=1).cpu().numpy()
        return corr_matrix_np
    else:
        num_corrs = min(scores.shape[0], num_corrs)  # 确保不超过总行数
        selected_indices = torch.zeros(ref_pc_t.shape[0], dtype=torch.bool)  # 使用布尔数组来标记已选点
        corr_matrix = []

        for src_index in range(scores.shape[0]):
            # 找到当前源点对应的得分和索引
            row_scores = scores[src_index]
            best_ref_index = torch.argmax(row_scores)  # 找到当前行得分最高的参考点索引

            # 检查该参考点是否已经被选中
            if not selected_indices[best_ref_index]:  # 如果该参考点未被选中
                selected_indices[best_ref_index] = True  # 标记该参考点为已选
                corr_matrix.append(torch.cat((src_pc_t[src_index], ref_pc_t[best_ref_index])))

                # 如果已经收集到 num_corrs 个点对，停止
                if len(corr_matrix) == num_corrs:
                    break

        # 将 corr_matrix 转换为张量并处理
        corr_matrix_np = torch.stack(corr_matrix).cpu().numpy()
        return corr_matrix_np
def uav_callback(point_cloud_msg):
    global gd_list_uav, data_list_uav, gd_list_omni
    start_time = time.time()
    # 将 PointCloud2 消息转换为 NumPy 数组
    points = pc2.read_points(point_cloud_msg, field_names=("x", "y", "z"), skip_nans=True)
    points_array = np.array(list(points)).astype(np.float32)
    scene_idx = points_array[-2][0].astype(np.int32)
    position_point = points_array[-1]
    points_array = points_array[:-2,:]
    #可视化原始点云
    # pcd = o3d.geometry.PointCloud()
    # pcd.points = o3d.utility.Vector3dVector(points_array)
    # pcd_save_path = uav_data_save_dir + str(scene_idx) + '_orgin.pcd'
    # o3d.io.write_point_cloud(pcd_save_path, pcd)
    with torch.no_grad():
        data = load_np_as_tensor(points_array)
        with lprmodel_lock:
            output = lprmodel(data)
        gd = output['embeddings'].squeeze(0).cpu().detach().numpy().astype(np.float32)# (256,)
        gd = gd / np.linalg.norm(gd, ord=2)
        sparse_pc = output['dense_coords'][0].cpu().detach().numpy().astype(np.float32)# (N,3)
        pf = output['dense_feats'][0].cpu().detach().numpy().astype(np.float32)# (N,256)
        if sparse_pc.shape[0] > 10000:
            indices = np.random.choice(sparse_pc.shape[0], 10000, replace=False)  # 生成不重复的随机索引
            sparse_pc = sparse_pc[indices]
            pf = pf[indices]
        pf = pf / np.linalg.norm(pf, ord=2, axis=1, keepdims=True)
        #可视化sparse_pc pf gd 
        pcd = o3d.geometry.PointCloud()
        pcd.points = o3d.utility.Vector3dVector(sparse_pc)
        gd_save_path =  uav_data_save_dir + str(scene_idx) + '_c_gd.pickle'
        write_pickle(gd, gd_save_path)
        # pcd_save_path = uav_data_save_dir + str(scene_idx) + '_c_dense.pcd'
        # o3d.io.write_point_cloud(pcd_save_path, pcd)
        # pf_save_path = uav_data_save_dir + str(scene_idx) + '_c_pf.pickle'
        # write_pickle(pf, pf_save_path)

        # publish_pc(uav_pc_publisher, sparse_pc, scene_idx)

        data_dict = {}
        data_dict['pf'] = pf
        data_dict['sparse_pc'] = sparse_pc
        data_dict['pcd'] = pcd
        data_dict['scene_idx'] = scene_idx
        data_dict['pos'] = position_point
        data_list_uav.append(data_dict)
        gd_list_uav.append(gd)
        if scene_idx > singleloop_begin_frame:
            kd_tree_single_uav = KDTree([gd for gd in gd_list_uav[:-singleloop_begin_frame]])
            distances, indices = kd_tree_single_uav.query(gd, k=topk)
            print(f'for geneous {geneous_uav} scene {scene_idx}, find geneous {geneous_uav}: {indices[0]} {indices[1]} {indices[2]}')
            for idx in indices:
                ref_idx = data_list_uav[idx]['scene_idx']
                if np.linalg.norm(position_point[:2] - data_list_uav[idx]['pos'][:2]) < 25 + singleloop_th_ratio * abs(scene_idx - idx):
                    if use_ransac:
                        ransac_result = o3d.pipelines.registration.registration_ransac_based_on_feature_matching(
                            pcd,
                            data_list_uav[idx]['pcd'],
                            make_open3d_feature_from_numpy(pf),
                            make_open3d_feature_from_numpy(data_list_uav[idx]['pf']),
                            False, ransac_max_corr_dist,
                            o3d.pipelines.registration.TransformationEstimationPointToPoint(), 3, [
                                o3d.pipelines.registration.CorrespondenceCheckerBasedOnDistance(ransac_max_corr_dist)
                            ], o3d.pipelines.registration.RANSACConvergenceCriteria(10000, 0.99)
                        )
                        publish_ransac_results(ransac_result.transformation, geneous_uav, scene_idx, geneous_uav, ref_idx)
                    else:
                        corr_matrix = find_corr_matrix(sparse_pc, pf, data_list_uav[idx]['sparse_pc'], data_list_uav[idx]['pf'], 3000, False)
                        if corr_matrix.size == 0 or corr_matrix.shape[0] < corrs_num_th:
                            continue
                        #保存对应关系矩阵
                        # save_matrix_path = uav_data_save_dir + str(geneous_uav) + '_' + str(scene_idx) + '_' + str(ref_idx) + 'corrs.txt'
                        # np.savetxt(save_matrix_path, corr_matrix, fmt='%.6f', delimiter=' ')
                        publish_corrs(corr_matrix, geneous_uav, scene_idx, geneous_uav, ref_idx)
        if len(gd_list_omni) > topk:
            kd_tree_cross_uav = KDTree([gd_cross for gd_cross in gd_list_omni])
            distances, indices = kd_tree_cross_uav.query(gd, k=topk)
            print(f'for geneous {geneous_uav} scene {scene_idx}, find geneous {geneous_omni}: {indices[0]} {indices[1]} {indices[2]}')
            for idx in indices:
                ref_idx = data_list_omni[idx]['scene_idx']
                if global_T is not None:
                    scene_dis = np.linalg.inv(global_T)[:3, :] @ np.vstack((position_point.T, [[1]])) - data_list_omni[idx]['pos']
                    if np.linalg.norm(scene_dis[:2, :]) > cross_loop_check_radis:
                        continue
                if use_ransac:
                    ransac_result = o3d.pipelines.registration.registration_ransac_based_on_feature_matching(
                        pcd,
                        data_list_omni[idx]['pcd'],
                        make_open3d_feature_from_numpy(pf),
                        make_open3d_feature_from_numpy(data_list_omni[idx]['pf']),
                        False, ransac_max_corr_dist,
                        o3d.pipelines.registration.TransformationEstimationPointToPoint(), 3, [
                            o3d.pipelines.registration.CorrespondenceCheckerBasedOnDistance(ransac_max_corr_dist)
                        ], o3d.pipelines.registration.RANSACConvergenceCriteria(10000, 0.99)
                    )
                    publish_ransac_results(ransac_result.transformation, geneous_uav, scene_idx, geneous_omni, ref_idx)
                else:
                    corr_matrix = find_corr_matrix(sparse_pc, pf, data_list_omni[idx]['sparse_pc'], data_list_omni[idx]['pf'], 3000, False)
                    if corr_matrix.size == 0 or corr_matrix.shape[0] < corrs_num_th:
                        continue
                    # save_matrix_path = uav_data_save_dir + 'uav' + str(scene_idx) + '_omni' + str(ref_idx) + 'corrs.txt'
                    # np.savetxt(save_matrix_path, corr_matrix, fmt='%.6f', delimiter=' ')
                    publish_corrs(corr_matrix, geneous_uav, scene_idx, geneous_omni, ref_idx)
        torch.cuda.empty_cache()

    end_time = time.time()
    execution_time = end_time - start_time
    rospy.loginfo(f"uav scene {scene_idx} sub {points_array.shape[0]} points, "
                  f"publish {sparse_pc.shape[0]} points, callback time: {execution_time} 秒")
def omni_callback(point_cloud_msg):
    global gd_list_omni, data_list_omni, gd_list_uav
    start_time = time.time()
    # 将 PointCloud2 消息转换为 NumPy 数组
    points = pc2.read_points(point_cloud_msg, field_names=("x", "y", "z"), skip_nans=True)
    points_array = np.array(list(points)).astype(np.float32)
    scene_idx = points_array[-2][0].astype(np.int32)
    position_point = points_array[-1]
    points_array = points_array[:-2,:]
    #可视化原始点云
    # pcd = o3d.geometry.PointCloud()
    # pcd.points = o3d.utility.Vector3dVector(points_array)
    # pcd_save_path = omni_data_save_dir + str(scene_idx) + '_orgin.pcd'
    # o3d.io.write_point_cloud(pcd_save_path, pcd)
    with torch.no_grad():
        data = load_np_as_tensor(points_array)
        with lprmodel_lock:
            output = lprmodel(data)
        gd = output['embeddings'].squeeze(0).cpu().detach().numpy().astype(np.float32)# (256,)
        gd = gd / np.linalg.norm(gd, ord=2)
        sparse_pc = output['dense_coords'][0].cpu().detach().numpy().astype(np.float32)# (N,3)
        pf = output['dense_feats'][0].cpu().detach().numpy().astype(np.float32)# (N,256)
        if sparse_pc.shape[0] > 10000:
            indices = np.random.choice(sparse_pc.shape[0], 10000, replace=False)  # 生成不重复的随机索引
            sparse_pc = sparse_pc[indices]
            pf = pf[indices]
        pf = pf / np.linalg.norm(pf, ord=2, axis=1, keepdims=True)
        #可视化sparse_pc pf gd 
        pcd = o3d.geometry.PointCloud()
        pcd.points = o3d.utility.Vector3dVector(sparse_pc)
        gd_save_path =  omni_data_save_dir + str(scene_idx) + '_b_gd.pickle'
        write_pickle(gd, gd_save_path)
        # pcd_save_path = omni_data_save_dir + str(scene_idx) + '_b_dense.pcd'
        # o3d.io.write_point_cloud(pcd_save_path, pcd)
        # pf_save_path = omni_data_save_dir + str(scene_idx) + '_b_pf.pickle'
        # write_pickle(pf, pf_save_path)

        # publish_pc(omni_pc_publisher, sparse_pc, scene_idx)

        data_dict = {}
        data_dict['pf'] = pf
        data_dict['sparse_pc'] = sparse_pc
        data_dict['pcd'] = pcd
        data_dict['scene_idx'] = scene_idx
        data_dict['pos'] = position_point
        data_list_omni.append(data_dict)
        gd_list_omni.append(gd)
        if scene_idx > singleloop_begin_frame:
            kd_tree_single_omni = KDTree([gd for gd in gd_list_omni[:-singleloop_begin_frame]])
            distances, indices = kd_tree_single_omni.query(gd, k=topk)
            print(f'for geneous {geneous_omni} scene {scene_idx}, find geneous {geneous_omni}: {indices[0]} {indices[1]} {indices[2]}')
            for idx in indices:
                ref_idx = data_list_omni[idx]['scene_idx']
                if np.linalg.norm(position_point[:2] - data_list_omni[idx]['pos'][:2]) < 25 + singleloop_th_ratio * abs(scene_idx - idx):
                    if use_ransac:
                        ransac_result = o3d.pipelines.registration.registration_ransac_based_on_feature_matching(
                            pcd,
                            data_list_omni[idx]['pcd'],
                            make_open3d_feature_from_numpy(pf),
                            make_open3d_feature_from_numpy(data_list_omni[idx]['pf']),
                            False, ransac_max_corr_dist,
                            o3d.pipelines.registration.TransformationEstimationPointToPoint(), 3, [
                                o3d.pipelines.registration.CorrespondenceCheckerBasedOnDistance(ransac_max_corr_dist)
                            ], o3d.pipelines.registration.RANSACConvergenceCriteria(10000, 0.99)
                        )
                        publish_ransac_results(ransac_result.transformation, geneous_omni, scene_idx, geneous_omni, ref_idx)
                    else:
                        corr_matrix = find_corr_matrix(sparse_pc, pf, data_list_omni[idx]['sparse_pc'], data_list_omni[idx]['pf'], 3000, False)
                        if corr_matrix.size == 0 or corr_matrix.shape[0] < corrs_num_th:
                            continue
                        #保存对应关系矩阵
                        # save_matrix_path = omni_data_save_dir + str(geneous_omni) + '_' + str(scene_idx) + '_' + str(ref_idx) + 'corrs.txt'
                        # np.savetxt(save_matrix_path, corr_matrix, fmt='%.6f', delimiter=' ')
                        publish_corrs(corr_matrix, geneous_omni, scene_idx, geneous_omni, ref_idx)
        if len(gd_list_uav) > topk:
            kd_tree_cross_omni = KDTree([gd_cross for gd_cross in gd_list_uav])
            distances, indices = kd_tree_cross_omni.query(gd, k=topk)
            print(f'for geneous {geneous_omni} scene {scene_idx}, find geneous {geneous_uav}: {indices[0]} {indices[1]} {indices[2]}')
            for idx in indices:
                ref_idx = data_list_uav[idx]['scene_idx']
                if global_T is not None:
                    scene_dis = global_T[:3, :] @ np.vstack((position_point.T, [[1]])) - data_list_uav[idx]['pos']
                    if np.linalg.norm(scene_dis[:2, :]) > cross_loop_check_radis:
                        continue
                if use_ransac:
                    ransac_result = o3d.pipelines.registration.registration_ransac_based_on_feature_matching(
                        pcd,
                        data_list_uav[idx]['pcd'],
                        make_open3d_feature_from_numpy(pf),
                        make_open3d_feature_from_numpy(data_list_uav[idx]['pf']),
                        False, ransac_max_corr_dist,
                        o3d.pipelines.registration.TransformationEstimationPointToPoint(), 3, [
                            o3d.pipelines.registration.CorrespondenceCheckerBasedOnDistance(ransac_max_corr_dist)
                        ], o3d.pipelines.registration.RANSACConvergenceCriteria(10000, 0.99)
                    )
                    publish_ransac_results(ransac_result.transformation, geneous_omni, scene_idx, geneous_uav, ref_idx)
                else:
                    corr_matrix = find_corr_matrix(sparse_pc, pf, data_list_uav[idx]['sparse_pc'], data_list_uav[idx]['pf'], 3000, False)
                    if corr_matrix.size == 0 or corr_matrix.shape[0] < corrs_num_th:
                        continue
                    # save_matrix_path = omni_data_save_dir + 'omni' + str(scene_idx) + '_uav' + str(ref_idx) + 'corrs.txt'
                    # np.savetxt(save_matrix_path, corr_matrix, fmt='%.6f', delimiter=' ')
                    publish_corrs(corr_matrix, geneous_omni, scene_idx, geneous_uav, ref_idx)
        torch.cuda.empty_cache()

    end_time = time.time()
    execution_time = end_time - start_time
    rospy.loginfo(f"omni scene {scene_idx} sub {points_array.shape[0]} points, "
                  f"publish {sparse_pc.shape[0]} points, callback time: {execution_time} 秒")
def main():
    global corr_matrix_publisher, ransac_result_publisher, uav_pc_publisher, omni_pc_publisher
    rospy.init_node('gapr', anonymous=True)
    data_list_uav = []
    gd_list_uav = []
    data_list_omni = []
    gd_list_omni = []
    rospy.Subscriber('/cloud_scene_uav', PointCloud2, uav_callback)
    rospy.Subscriber('/cloud_scene_omni', PointCloud2, omni_callback)
    rospy.Subscriber('/global_transformation', PointCloud2, global_T_callback)
    uav_pc_publisher = rospy.Publisher('/sparse_pc_uav', PointCloud2, queue_size=100)
    omni_pc_publisher = rospy.Publisher('/sparse_pc_omni', PointCloud2, queue_size=100)

    corr_matrix_publisher = rospy.Publisher('/corrs_matrix', PointCloud2, queue_size=100)
    ransac_result_publisher = rospy.Publisher('/ransac_results', PointCloud2, queue_size=50)

    spin_thread = threading.Thread(target=rospy.spin)
    spin_thread.start()

if __name__ == '__main__':
    if torch.cuda.is_available():
        device = "cuda"
    lprmodel = LPRModel()
    lprmodel.load('src/GA-SLAM/pretrain/Min_Loss.pth', device)
    lprmodel.model = lprmodel.model.to(device)
    lprmodel.model.eval()
    print(f"topk: {topk}")
    print(f"geneous_uav: {geneous_uav}")
    print(f"geneous_omni: {geneous_omni}")
    print(f"singleloop_th_ratio: {singleloop_th_ratio}")
    print(f"singleloop_begin_frame: {singleloop_begin_frame}")
    print(f"cross_loop_check_radis: {cross_loop_check_radis}")
    print(f"corrs_num_th: {corrs_num_th}")
    print(f"ransac_max_corr_dist: {ransac_max_corr_dist}")
    print(f"uav_data_save_dir: {uav_data_save_dir}")
    print(f"omni_data_save_dir: {omni_data_save_dir}")
    print('Ready to generate gd and pf !')
    main()