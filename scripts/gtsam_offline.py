import numpy as np
import open3d as o3d
import glob
import os
import time
from tools.pickle_tools import *
from tools.pipeline_utils import *
import gtsam
from gtsam import Pose3, Values, BetweenFactorPose3, noiseModel, NonlinearFactorGraph, PriorFactorPose3
from gtsam.symbol_shorthand import X  # Symbolic shortcuts for robot A
from gtsam.symbol_shorthand import Y  # Symbolic shortcuts for robot B
def get_files(path, extension):
    return glob.glob(os.path.join(path, f'*{extension}'))
def print_np(a, logger=None):
    for a_ in a:
        print(f'{a_[0]:.3f}\t {a_[1]:.3f}\t {a_[2]:.3f}\t {a_[3]:.3f}')
def load_pose_from_txt(file_path):
    with open(file_path, 'r') as f:
        pose = []
        for line in f:
            row = list(map(float, line.split()))
            pose.append(row)
        pose = np.array(pose)
    return pose
def graph_optimize(trans_db, trans_q, trans_cross, pose_list_db, pose_list_q):
    # trans_cross = []
    # trans_db = []
    # pose_list_db = []
    # trans_q = []
    # pose_list_q = []
    # g_T = np.array([
    #     [-0.991942, -0.126687, -0.000293, -4.632540],
    #     [0.126675, -0.991812, -0.016145, 1.718110],
    #     [0.001756, -0.016053, 0.999868, -0.183666],
    #     [0.000000, 0.000000, 0.000000, 1.000000]
    # ])
    initial_estimate = Values()
    graph = NonlinearFactorGraph()

    odom_noise_score = 1e-3
    loop_noise_score = 1e-4
    prior_noise_score = 10
    odom_noise_vector = [odom_noise_score, odom_noise_score, odom_noise_score, odom_noise_score, odom_noise_score, odom_noise_score]
    loop_noise_vector = [loop_noise_score, loop_noise_score, loop_noise_score, loop_noise_score, loop_noise_score, loop_noise_score]
    prior_noise_vector = [prior_noise_score, prior_noise_score, prior_noise_score, prior_noise_score, prior_noise_score, prior_noise_score]

    odom_noise = gtsam.noiseModel.Diagonal.Sigmas(odom_noise_vector)

    robust_kernel = gtsam.noiseModel.mEstimator.Huber.Create(10.0)
    base_loop_noise = gtsam.noiseModel.Diagonal.Sigmas(loop_noise_vector)
    loop_noise = gtsam.noiseModel.Robust.Create(robust_kernel, base_loop_noise)
    base_prior_noise = gtsam.noiseModel.Diagonal.Sigmas(prior_noise_vector)
    prior_noise = gtsam.noiseModel.Robust.Create(gtsam.noiseModel.mEstimator.Huber.Create(10.0), base_prior_noise)

    odom_noise = noiseModel.Isotropic.Sigma(6, 0.001)  # 6自由度，噪声0.1
    loop_noise = noiseModel.Isotropic.Sigma(6, 0.0001)  # 6自由度，噪声0.1
    # prior_noise = noiseModel.Isotropic.Sigma(6, 0.1)  # 6自由度，噪声0.1

    # 添加初始估计
    for i in range(len(pose_list_db)):
        initial_estimate.insert(X(i), Pose3( pose_list_db[i]))  # uav的场景
    for i in range(len(pose_list_q)):
        initial_estimate.insert(Y(i), Pose3(pose_list_q[i]))  # omni的场景
    # 添加因子
    for constraint in trans_db:
        i, j, trans = constraint
        trans = np.linalg.inv(trans)
        pose = Pose3(trans)
        if i + 1 == j:
            graph.add(BetweenFactorPose3(X(i), X(j), pose, odom_noise))
        else:
            graph.add(BetweenFactorPose3(X(i), X(j), pose, loop_noise))

    for constraint in trans_q:
        i, j, trans = constraint
        trans = np.linalg.inv(trans)
        pose = Pose3(trans)
        if i + 1 == j:
            graph.add(BetweenFactorPose3(Y(i), Y(j), pose, odom_noise))
        else:
            graph.add(BetweenFactorPose3(Y(i), Y(j), pose, loop_noise))

    for constraint in trans_cross:
        i, j, trans = constraint
        trans = np.linalg.inv(trans)
        pose = Pose3(trans)
        graph.add(BetweenFactorPose3(Y(i), X(j), pose, loop_noise))
        # initial_estimate.update(X(j), Pose3(g_T @ pose_list_db[j]))

    optimizer = gtsam.LevenbergMarquardtOptimizer(graph, initial_estimate)
    print("Initial error:", graph.error(initial_estimate))
    result = optimizer.optimize()
    print("Final error:", graph.error(result))
    pose_x = []
    pose_y = []
    for i in range(len(pose_list_db)):
        pose_Xi = result.atPose3(X(i)).matrix()
        pose_x.append(pose_Xi)
        # print(f"Pose of {i}c : ")
        # print_np(pose_Xi)
    for i in range(len(pose_list_q)):
        pose_Yi = result.atPose3(Y(i)).matrix()
        pose_y.append(pose_Yi)
        # print(f"Pose of {i}b : ")
        # print_np(pose_Yi)

    return pose_x, pose_y
def mergemap(poselist_db, pcFiles_db, poselist_q, pcFiles_q, output_file):
    uav_pcd = o3d.geometry.PointCloud()
    omni_pcd = o3d.geometry.PointCloud()
    merged_point_cloud = o3d.geometry.PointCloud()
    for i in range(len(poselist_db)):
        pcd = o3d.io.read_point_cloud(pcFiles_db[i])
        T = poselist_db[i]
        pcd.transform(T)
        color = [0, 0, 1]
        pcd.colors = o3d.utility.Vector3dVector(np.tile(color, (np.asarray(pcd.points).shape[0], 1)))
        uav_pcd += pcd
    for i in range(len(poselist_q)):
        pcd = o3d.io.read_point_cloud(pcFiles_q[i])
        T = poselist_q[i]
        pcd.transform(T)
        color = [1, 0, 0]
        pcd.colors = o3d.utility.Vector3dVector(np.tile(color, (np.asarray(pcd.points).shape[0], 1)))
        omni_pcd += pcd

    merged_point_cloud = uav_pcd + omni_pcd
    # o3d.io.write_point_cloud('/home/ls/litang-uav-aftloop.pcd', uav_pcd)
    # o3d.io.write_point_cloud('/home/ls/litang-omni-aftloop.pcd', omni_pcd)
    o3d.io.write_point_cloud(output_file, merged_point_cloud)
    o3d.visualization.draw_geometries([merged_point_cloud],
                                      window_name="Point Cloud Registration",
                                      width=3000, height=1500)

basePath = '/home/ls/DATASET/data-zonghelou/'
database = 'uav-c35-s5'
query = 'omni-c35-s5'
loopfile_path = "/home/ls/GA-SLAM_copy/loop_trans_zonghelou-s5.txt"
output_file = '/home/ls/gtsam_offline.pcd'
pcFiles_db = get_files(basePath + database, '_pc.pcd') if basePath != '' and database != '' else []
pcFiles_db.sort(key=lambda x: int(x.split('/')[-1].split('_')[0]))
trans_db = []
robotname_db = pcFiles_db[0].split('/')[-1].split('_')[1] if len(pcFiles_db) > 0 else None
filesCount_db = len(pcFiles_db)
db_list = []
gd_list_db = []
pose_list_db = []
for i in range(filesCount_db):
    index = pcFiles_db[i].split('/')[-1].split('_')[0]
    data_dict_db = {}
    prefix = basePath + database + '/' + pcFiles_db[i].split('/')[-1].split('pc')[0]
    data_dict_db['pc'] = prefix + 'pc.pcd'
    data_dict_db['pose'] = load_pose_from_txt(prefix + 'pose.txt')
    pose_list_db.append(data_dict_db['pose'])
    if i:  # SLAM约束
        tran = db_list[-1]['pose'] @ np.linalg.inv(data_dict_db['pose'])
        trans_db.append([i - 1, i, tran])
    db_list.append(data_dict_db)

trans_cross = []
pcFiles_q = get_files(basePath + query, '_pc.pcd') if basePath != '' and query != '' else []
pcFiles_q.sort(key=lambda x: int(x.split('/')[-1].split('_')[0]))
trans_q = []
robotname_q = pcFiles_q[0].split('/')[-1].split('_')[1] if len(pcFiles_q) > 0 else None
filesCount_q = len(pcFiles_q)
q_list = []
gd_list_q = []
pose_list_q = []
for i in range(filesCount_q):  # range(filesCount_q)  tqdm(range(filesCount_q))
    data_dict_q = {}
    index = pcFiles_q[i].split('/')[-1].split('_')[0]
    prefix = basePath + query + '/' + pcFiles_q[i].split('/')[-1].split('pc')[0]
    data_dict_q['pose'] = load_pose_from_txt(prefix + 'pose.txt')
    pose_list_q.append(data_dict_q['pose'])
    data_dict_q['pc'] = prefix + 'pc.pcd'
    if i:  # SLAM约束
        tran = q_list[-1]['pose'] @ np.linalg.inv(data_dict_q['pose'])
        trans_q.append([i - 1, i, tran])
    q_list.append(data_dict_q)

with open(loopfile_path, 'r') as file:
    lines = file.readlines()
    for i in range(0, len(lines), 5):
        # 获取节点索引（第一行的第二个数字）
        src_geneous = lines[i].split()[0]
        src_node_index = int(lines[i].split()[1])
        ref_geneous = lines[i].split()[2]
        ref_node_index = int(lines[i].split()[3])

        # 读取4x4矩阵的4行
        matrix = []
        for j in range(1, 5):
            row = list(map(float, lines[i + j].split()))
            matrix.append(row)
        tran = np.array(matrix)

        if src_geneous == ref_geneous:
            if src_geneous == 'A':
                trans_db.append([src_node_index, ref_node_index, tran])
            else:
                trans_q.append([src_node_index, ref_node_index, tran])
        else:
            if src_geneous == 'A':
                trans_cross.append([ref_node_index, src_node_index, np.linalg.inv(tran)])
            else:
                trans_cross.append([src_node_index, ref_node_index, tran])
start_time = time.time()
pose_list_db, pose_list_q = graph_optimize(trans_db, trans_q, trans_cross, pose_list_db, pose_list_q)
end_time = time.time()  # 结束计时
elapsed_time = end_time - start_time  # 计算运行时间
print(f"运行时间：{elapsed_time:.4f} 秒")
mergemap(pose_list_db, pcFiles_db, pose_list_q, pcFiles_q, output_file)

