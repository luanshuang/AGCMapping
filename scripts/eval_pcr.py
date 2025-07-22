import open3d as o3d
import numpy as np
from tools.pickle_tools import *
from tools.pointcloud import *

def measure_point_cloud_resolution_from_npy(npy_path):
    """
    测量 .npy 点云文件的分辨率（平均最近邻距离）。

    参数:
        npy_path (str): 点云的 .npy 文件路径。

    返回:
        float: 点云的平均分辨率。
    """
    # 加载 .npy 文件
    try:
        points = np.load(npy_path)
        if points.ndim != 2 or points.shape[1] < 3:
            raise ValueError("点云数据格式不正确，应该为 N×3 或 N×D 的数组。")
    except Exception as e:
        raise ValueError(f"加载点云文件失败：{e}")

    print(f"点云加载成功，点数: {points.shape[0]}")

    # 构建 Open3D 点云对象
    pcd = o3d.geometry.PointCloud()
    pcd.points = o3d.utility.Vector3dVector(points[:, :3])  # 只使用前三列作为点的坐标

    # 计算最近邻
    kdtree = o3d.geometry.KDTreeFlann(pcd)
    distances = []

    for point in pcd.points:
        _, idx, dist = kdtree.search_knn_vector_3d(point, 2)  # 搜索最近的两个点（包括自己）
        if len(dist) > 1:
            distances.append(np.sqrt(dist[1]))  # dist[1] 是最近邻的平方距离

    # 计算平均分辨率
    avg_resolution = np.mean(distances)
    print(f"点云的平均分辨率为: {avg_resolution:.6f}")
    return avg_resolution
def ransac(src_pc, src_pf, ref_pc, ref_pf, max_dis):
    ransac_result1 = o3d.pipelines.registration.registration_ransac_based_on_feature_matching(
        src_pcd,
        ref_pcd,
        make_open3d_feature_from_numpy(src_pf),
        make_open3d_feature_from_numpy(dense_pf_dict[j]),
        False, ransac_max_dis,
        o3d.pipelines.registration.TransformationEstimationPointToPoint(), 3, [
            o3d.pipelines.registration.CorrespondenceCheckerBasedOnDistance(ransac_max_dis)
        ], o3d.pipelines.registration.RANSACConvergenceCriteria(1000, 0.99)
    )

if __name__ == "__main__":
    # 替换为你的点云 .npy 文件路径
    point_cloud_path = "/home/ls/DATASET/GAPR_data/benchmark/evaluate_pcr/items/000011/sparse_pc.npy"
    try:
        resolution = measure_point_cloud_resolution_from_npy(point_cloud_path)
    except Exception as e:
        print("错误:", e)
