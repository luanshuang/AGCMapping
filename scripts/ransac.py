import numpy as np
import open3d as o3d
from tools.pickle_tools import *
from tools.pointcloud import *
import time
def print_np(a, logger=None):
    for a_ in a:
        print(f'{a_[0]:.3f}\t {a_[1]:.3f}\t {a_[2]:.3f}\t {a_[3]:.3f}')
def ransac_gicp(src_pcd_file, ref_pcd_file, src_pf_file, ref_pf_file):
    src_pcd = o3d.io.read_point_cloud(src_pcd_file)
    src_pc = np.asarray(src_pcd.points)
    ref_pcd = o3d.io.read_point_cloud(ref_pcd_file)
    ref_pc = np.asarray(ref_pcd.points)
    src_pf = read_pickle(src_pf_file)
    ref_pf = read_pickle(ref_pf_file)
    ransac_max_dis = 2.0
    start_time = time.time()
    ransac_result1 = o3d.pipelines.registration.registration_ransac_based_on_feature_matching(
                    src_pcd,
                    ref_pcd,
                    make_open3d_feature_from_numpy(src_pf),
                    make_open3d_feature_from_numpy(ref_pf),
                    False, ransac_max_dis,
                    o3d.pipelines.registration.TransformationEstimationPointToPoint(), 3, [
                        o3d.pipelines.registration.CorrespondenceCheckerBasedOnDistance(ransac_max_dis)
                    ], o3d.pipelines.registration.RANSACConvergenceCriteria(1000, 0.99)
                )
    end_time = time.time()  # 结束计时
    elapsed_time = end_time - start_time  # 计算运行时间
    print(f"运行时间：{elapsed_time:.4f} 秒")
    trans_est1 = ransac_result1.transformation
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
    end_time = time.time()  # 结束计时
    elapsed_time = end_time - start_time  # 计算运行时间
    print(f"运行时间：{elapsed_time:.4f} 秒")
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
    src_pcd_file = "/home/ls/data/omni-c35-d-p1/3_b_dense.pcd"
    ref_pcd_file = "/home/ls/data/uav-c35/20_c_dense.pcd"
    src_pf_file = "/home/ls/data/omni-c35-d-p1/3_b_dense_pf.pickle"
    ref_pf_file = "/home/ls/data/uav-c35/20_c_dense_pf.pickle"
    ransac_gicp(src_pcd_file, ref_pcd_file, src_pf_file, ref_pf_file)