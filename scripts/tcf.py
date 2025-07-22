from tools.pickle_tools import *
import numpy as np
import open3d as o3d
import torch
import time
import subprocess
def print_np(a, logger=None):
    for a_ in a:
        print(f'{a_[0]:.3f}\t {a_[1]:.3f}\t {a_[2]:.3f}\t {a_[3]:.3f}')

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

def tcf_gicp(src_pcd_file, ref_pcd_file, src_pf_file, ref_pf_file):
    src_pcd = o3d.io.read_point_cloud(src_pcd_file)
    src_pc = np.asarray(src_pcd.points)
    ref_pcd = o3d.io.read_point_cloud(ref_pcd_file)
    ref_pc = np.asarray(ref_pcd.points)
    src_pf = read_pickle(src_pf_file)
    ref_pf = read_pickle(ref_pf_file)
    corr_matrix = find_corr_matrix(src_pc, src_pf, ref_pc, ref_pf, 10000, False)

    np.savetxt('/home/ls/TCF/match.txt', corr_matrix, delimiter=" ")

    subprocess.run(['./demo'], cwd='/home/ls/TCF/build')

    trans_est1 = np.loadtxt("/home/ls/TCF/transformation.txt")

    src_pcd.transform(trans_est1)
    src_pcd.paint_uniform_color([0, 0, 1])
    ref_pcd.paint_uniform_color([1, 0, 0])
    o3d.visualization.draw_geometries([src_pcd, ref_pcd],
                                          window_name="Point Cloud Registration",
                                          width=3000, height=1500)
    print_np(trans_est1)

    src_pcd.transform(np.linalg.inv(trans_est1))
    start_time = time.time()
    ransac_result2 = o3d.pipelines.registration.registration_generalized_icp(
        source=src_pcd, target=ref_pcd,
        init=trans_est1,
        max_correspondence_distance=0.8,
        # max_correspondence_distance=self.config.feature_voxel_size * 1.3,
        estimation_method=o3d.pipelines.registration.TransformationEstimationForGeneralizedICP(),
        criteria=o3d.pipelines.registration.ICPConvergenceCriteria(max_iteration=300)
    )
    trans_est2 = ransac_result2.transformation
    src_pcd.transform(trans_est2)
    src_pcd.paint_uniform_color([0, 0, 1])
    ref_pcd.paint_uniform_color([1, 0, 0])
    o3d.visualization.draw_geometries([src_pcd, ref_pcd],
                                      window_name="Point Cloud Registration",
                                      width=3000, height=1500)
    print_np(trans_est2)
    return trans_est2

if __name__ == '__main__':
    src_pcd_file = "/home/ls/ga-test/litang/omni-c35/126_b_dense.pcd"
    ref_pcd_file = "/home/ls/ga-test/litang/uav-c35/75_c_dense.pcd"
    src_pf_file = "/home/ls/ga-test/litang/omni-c35/126_b_pf.pickle"
    ref_pf_file = "/home/ls/ga-test/litang/uav-c35/75_c_pf.pickle"
    tcf_gicp(src_pcd_file, ref_pcd_file, src_pf_file, ref_pf_file)