import numpy as np
from scipy.spatial.transform import Rotation as R


def convert_tum_to_euler(tum_file, output_file):
    # 打开输入和输出文件
    with open(tum_file, 'r') as infile, open(output_file, 'w') as outfile:
        for line in infile:
            # 跳过空行
            if not line.strip():
                continue

            # 解析 TUM 格式中的每行数据
            data = line.strip().split()
            timestamp = data[0]
            x = float(data[1])
            y = float(data[2])
            z = float(data[3])
            qx = float(data[4])
            qy = float(data[5])
            qz = float(data[6])
            qw = float(data[7])

            # 将四元数转换为欧拉角 (roll, pitch, yaw)
            quat = [qx, qy, qz, qw]
            rotation = R.from_quat(quat)
            euler_angles = rotation.as_euler('xyz', degrees=True)  # 获取 roll, pitch, yaw (单位: 度)

            roll, pitch, yaw = euler_angles

            # 将结果写入输出文件
            outfile.write(f"{x} {y} {z} {roll} {pitch} {yaw}\n")
def read_tum_trajectory(filename):
    trajectory = []
    with open(filename, 'r') as file:
        for line in file:
            # 跳过空行和注释
            if line.strip() == "" or line.startswith("#"):
                continue
            parts = line.strip().split()
            # 时间戳，位置，四元数
            timestamp = float(parts[0])
            x = float(parts[1])
            y = float(parts[2])
            z = float(parts[3])
            qx = float(parts[4])
            qy = float(parts[5])
            qz = float(parts[6])
            qw = float(parts[7])
            # 存储位姿数据
            trajectory.append((timestamp, x, y, z, qx, qy, qz, qw))
    return trajectory
# 写入TUM格式轨迹文件
def write_tum_trajectory(filename, trajectory):
    with open(filename, 'w') as file:
        for entry in trajectory:
            timestamp, x, y, z, qx, qy, qz, qw = entry
            file.write(f"{timestamp} {x} {y} {z} {qx} {qy} {qz} {qw}\n")


def inverse_quaternion(q):
    """返回四元数的逆"""
    return R.from_quat(q).inv()


def transform_relative(q1, t1, q2, t2):
    """计算两个变换(q1, t1)和(q2, t2)之间的相对变换(q_rel, t_rel)"""

    # 计算相对旋转 q_rel = q1 * q2^(-1)
    q_rel = R.from_quat(q1).inv() * R.from_quat(q2)

    # 计算相对平移 t_rel = t1 - q_rel * t2
    t_rel = t1 - q_rel.apply(t2)

    return q_rel.as_quat(), t_rel


def apply_transform(q, t, q_rel, t_rel):
    """使用相对变换(q_rel, t_rel)作用于(q, t)"""
    # 将四元数转换为Rotation对象
    q_rel_rot = R.from_quat(q_rel)
    q_rot = R.from_quat(q)

    # 计算新的四元数
    q_new = q_rel_rot * q_rot
    # 应用旋转并加上平移
    t_new = q_rel_rot.apply(t) + t_rel
    return q_new.as_quat(), t_new

# 主程序
def main(file1, file2, output_file):
    # 读取轨迹
    trajectory1 = read_tum_trajectory(file1)
    trajectory2 = read_tum_trajectory(file2)

    # 提取第一行（Pose0 和 Pose1）
    pose1 = trajectory1[207]
    pose2 = trajectory2[0]

    q1 = np.array(pose1[4:])
    q2 = np.array(pose2[4:])
    t1 = np.array(pose1[1:4])
    t2 = np.array(pose2[1:4])
    rotation1 = R.from_quat(q1)  # 四元数 (x, y, z, w) 格式
    R_matrix1 = rotation1.as_matrix()  # 获取 3x3 旋转矩阵

    # 创建 4x4 变换矩阵
    T1 = np.eye(4)
    T1[:3, :3] = R_matrix1  # 将旋转矩阵放入左上角
    T1[:3, 3] = t1  # 将平移量放入最后一列
    q_rel, t_rel = transform_relative(q1, t1, q2, t2)

    q1_reconstructed, t1_reconstructed = apply_transform(q2, t2, q_rel, t_rel)
    transformed_trajectory2 = []
    for pose in trajectory2:
        timestamp = pose[0]
        q = np.array(pose[4:])
        t = np.array(pose[1:4])
        q_new,t_new = apply_transform(q, t, q_rel, t_rel)
        pose_new = (timestamp, t_new[0], t_new[1], t_new[2], q_new[0], q_new[1], q_new[2], q_new[3])
        transformed_trajectory2.append(pose_new)

    # 保存转换后的第二个轨迹
    write_tum_trajectory(output_file, transformed_trajectory2)
    print(f"Converted trajectory saved to {output_file}")


if __name__ == "__main__":
    # 输入文件和输出文件路径
    file1 = "/home/ls/ros1bag/GrAco/g01.txt"
    file2 = "/home/ls/GA-SLAM_copy/poses/tum_g01.txt"
    output_file = "/home/ls/output_trajectory.txt"

    # main(file1, file2, output_file)
    output_file = '/home/ls/output_data1.txt'  # 输出的文件路径
    convert_tum_to_euler(file1, output_file)