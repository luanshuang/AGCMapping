from tools.pickle_tools import *
import numpy as np
import open3d as o3d
import torch
import time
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


src_pc = np.asarray(o3d.io.read_point_cloud("/home/ls/laji/51_b_dense.pcd").points)
ref_pc = np.asarray(o3d.io.read_point_cloud("/home/ls/laji/8_b_dense.pcd").points)
src_pf = read_pickle("/home/ls/laji/51_b_dense_pf.pickle")
ref_pf = read_pickle("/home/ls/laji/8_b_dense_pf.pickle")
start_time = time.time()
corr_matrix = find_corr_matrix(src_pc,src_pf,ref_pc,ref_pf,10000,False)
end_time = time.time()  # 结束计时
elapsed_time = end_time - start_time  # 计算运行时间
print(f"运行时间：{elapsed_time:.4f} 秒")
np.savetxt('/home/ls/TCF/match.txt', corr_matrix, delimiter=" ")