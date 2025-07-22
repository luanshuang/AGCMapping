import numpy as np
import open3d.cuda.pybind.core
from scipy.spatial.transform import Rotation as R
from ransac import *
from tcf import *
def print_np(a, logger=None):
    for a_ in a:
        print(f'{a_[0]:.3f}\t {a_[1]:.3f}\t {a_[2]:.3f}\t {a_[3]:.3f}')

def check_similar_T(T1, T2, angle_eps, t_eps, check_cross_init=False):
    """
    检查两个 4x4 变换矩阵是否相似

    :param T1: numpy.ndarray, 4x4 变换矩阵
    :param T2: numpy.ndarray, 4x4 变换矩阵
    :param angle_eps: float, 角度阈值 (单位: 度)
    :param t_eps: float, 平移阈值
    :param check_cross_init: bool, 是否输出调试信息
    :return: bool, 是否相似
    """
    # 提取旋转矩阵并转换为四元数
    q1 = R.from_matrix(T1[:3, :3]).as_quat()  # xyzw 格式
    q2 = R.from_matrix(T2[:3, :3]).as_quat()

    # 计算四元数的点积和角度差
    cos_theta = np.abs(np.dot(q1, q2))
    theta_rad = 2 * np.arccos(cos_theta)
    theta_deg = np.degrees(theta_rad)

    # 计算平移差
    delta_t = T1[:3, 3] - T2[:3, 3]

    # 打印调试信息
    if check_cross_init and not np.allclose(T2, np.eye(4)):
        print(f"check Angles: {theta_deg}")
        print(f"check delta_t: {delta_t[0]} {delta_t[1]} {delta_t[2]}")

    # 检查角度差和平移差是否在阈值范围内
    return theta_deg < angle_eps and np.linalg.norm(delta_t[:2]) < t_eps
def mean_transformation_matrices(matrices):
    """
    计算多个变换矩阵的均值，使用四元数方法处理旋转部分，平移部分直接取平均。

    参数:
        matrices: List[np.ndarray] -> 输入的4个4x4变换矩阵。

    返回:
        mean_matrix: np.ndarray -> 输出的均值变换矩阵。
    """
    if len(matrices) == 0:
        raise ValueError("输入矩阵列表为空！")

    # 提取旋转和平移
    quaternions = []
    translations = []

    for matrix in matrices:
        # 提取旋转矩阵
        rotation_matrix = matrix[:3, :3]
        # 将旋转矩阵转换为四元数
        quat = R.from_matrix(rotation_matrix).as_quat()  # 返回 [x, y, z, w]
        quaternions.append(quat)
        # 提取平移部分
        translations.append(matrix[:3, 3])

    # 转换为NumPy数组
    quaternions = np.array(quaternions)
    translations = np.array(translations)

    # 平均四元数（直接加权平均，随后归一化）
    mean_quaternion = np.mean(quaternions, axis=0)
    mean_quaternion /= np.linalg.norm(mean_quaternion)

    # 平均平移
    mean_translation = np.mean(translations, axis=0)

    # 将均值四元数转换回旋转矩阵
    mean_rotation = R.from_quat(mean_quaternion).as_matrix()

    # 构造均值变换矩阵
    mean_matrix = np.eye(4)
    mean_matrix[:3, :3] = mean_rotation
    mean_matrix[:3, 3] = mean_translation

    return mean_matrix
#
# src = '49'
# ref = '10'
# init_tran1 = np.loadtxt("/home/ls/ga-test/litang/omni-c35-0.2/" + src + "_b_pose.txt")
# init_tran2 = np.loadtxt("/home/ls/ga-test/litang/uav-c35-0.2/" + ref + "_c_pose.txt")
# pcd1 = "/home/ls/ga-test/litang/omni-c35-0.2/" + src + "_b_dense.pcd"
# pcd2 = "/home/ls/ga-test/litang/uav-c35-0.2/" + ref + "_c_dense.pcd"
# pf1 = "/home/ls/ga-test/litang/omni-c35-0.2/" + src + "_b_pf.pickle"
# pf2 = "/home/ls/ga-test/litang/uav-c35-0.2/" + ref + "_c_pf.pickle"
# tran = tcf_gicp(pcd1, pcd2, pf1, pf2)
# check_tran1 = init_tran2 @ tran @ np.linalg.inv(init_tran1)
# euler_angles = R.from_matrix(check_tran1[:3, :3]).as_euler('xyz', degrees=True)
# print_np(check_tran1)
# print("欧拉角 (XYZ顺序，单位：度)：", euler_angles)
#
# src = '8'
# ref = '88'
# init_tran1 = np.loadtxt("/home/ls/ga-test/litang/omni-c35-0.2/" + src + "_b_pose.txt")
# init_tran2 = np.loadtxt("/home/ls/ga-test/litang/uav-c35-0.2/" + ref + "_c_pose.txt")
# pcd1 = "/home/ls/ga-test/litang/omni-c35-0.2/" + src + "_b_dense.pcd"
# pcd2 = "/home/ls/ga-test/litang/uav-c35-0.2/" + ref + "_c_dense.pcd"
# pf1 = "/home/ls/ga-test/litang/omni-c35-0.2/" + src + "_b_pf.pickle"
# pf2 = "/home/ls/ga-test/litang/uav-c35-0.2/" + ref + "_c_pf.pickle"
# tran = tcf_gicp(pcd1, pcd2, pf1, pf2)
# check_tran2 = init_tran2 @ tran @ np.linalg.inv(init_tran1)
# euler_angles = R.from_matrix(check_tran2[:3, :3]).as_euler('xyz', degrees=True)
# print_np(check_tran2)
# print("欧拉角 (XYZ顺序，单位：度)：", euler_angles)
#
# # delat_T = np.linalg.inv(check_tran2) @ check_tran1
# # print("3欧拉角 (XYZ顺序，单位：度)：", R.from_matrix(delat_T[:3, :3]).as_euler('xyz', degrees=True))
#
# matrices = [check_tran2, check_tran2,check_tran1,check_tran1]
# mean_matrix = mean_transformation_matrices(matrices)
# print_np(mean_matrix)
# euler_angles = R.from_matrix(mean_matrix[:3, :3]).as_euler('xyz', degrees=True)
# print("欧拉角 (XYZ顺序，单位：度)：", euler_angles)
t1 = np.eye(4)
t2 = np.array([
    [0., -1.,  0., 0.],
    [1.,  0.,  0., 0.],
    [0.,  0.,  1., 0.],
    [0.,  0.,  0., 1.]
])
check_similar_T(t1,t2,30,10,True)


