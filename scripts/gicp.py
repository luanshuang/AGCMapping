import open3d as o3d
import numpy as np

def print_np(a, logger=None):
    for a_ in a:
        print(f'{a_[0]:.3f}\t {a_[1]:.3f}\t {a_[2]:.3f}\t {a_[3]:.3f}')
src_pcd = o3d.io.read_point_cloud("/home/ls/laji/51_b_dense.pcd")
src_pc = np.asarray(src_pcd.points)
ref_pcd = o3d.io.read_point_cloud("/home/ls/laji/7_b_dense.pcd")
ref_pc = np.asarray(ref_pcd.points)
init_tran = np.loadtxt("/home/ls/TCF/transformation.txt")
ransac_result2 = o3d.pipelines.registration.registration_generalized_icp(
        source=src_pcd, target=ref_pcd,
        init=init_tran,
        max_correspondence_distance=1.0,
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