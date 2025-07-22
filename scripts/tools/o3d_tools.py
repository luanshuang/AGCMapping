# Some of these functions are copied from: https://github.com/chrischoy/FCGF

import copy
import numpy as np
import open3d as o3d
import seaborn as sns
import matplotlib.pyplot as plt

'''
vis only for pointcloud
'''
def vis_o3d(ptcloud_xyz, colors=[]):
    FOR1 = o3d.geometry.TriangleMesh.create_coordinate_frame(size=15, origin=[0, 0, 0])
    if colors != []:
        ptcloud_xyz.colors = o3d.utility.Vector3dVector(colors)
    if isinstance(ptcloud_xyz, list):
        # ptcloud_xyz.append(FOR1)
        o3d.visualization.draw_geometries(ptcloud_xyz)
    else:
        # o3d.visualization.draw_geometries([ptcloud_xyz, FOR1])
        o3d.visualization.draw_geometries([ptcloud_xyz])


def set_color_for_o3d(pt, r, g, b):
    colorNp = np.zeros([pt.points.__len__(), 3])
    colorNp[:, 0] = r
    colorNp[:, 1] = g
    colorNp[:, 2] = b
    pt.colors = o3d.utility.Vector3dVector(colorNp)
    return pt


def vis_np(ptcloud_xyz, colors=[]):
    pcd = o3d.geometry.PointCloud()
    pcd.points = o3d.utility.Vector3dVector(ptcloud_xyz)
    if colors != []:
        pcd.colors = o3d.utility.Vector3dVector(colors)
    FOR1 = o3d.geometry.TriangleMesh.create_coordinate_frame(size=15, origin=[0, 0, 0])
    o3d.visualization.draw_geometries([FOR1, pcd])


def make_open3d_point_cloud(xyz, color=None):
    pcd = o3d.geometry.PointCloud()
    pcd.points = o3d.utility.Vector3dVector(xyz)
    if color is not None:
        if len(color) == 3:
            color = np.repeat(np.array(color)[np.newaxis, ...], xyz.shape[0], axis=0)
        pcd.colors = o3d.utility.Vector3dVector(color)
    return pcd


def generate3DKdtreeByNp(np):
    point_cloud = o3d.geometry.PointCloud()
    point_cloud.points = o3d.utility.Vector3dVector(np)
    return o3d.geometry.KDTreeFlann(point_cloud), point_cloud

def get_matching_indices(source, target, search_voxel_size, K=None):
    source_copy = copy.deepcopy(source)
    target_copy = copy.deepcopy(target)
    pcd_tree = o3d.geometry.KDTreeFlann(target_copy)

    match_inds = []
    for i, point in enumerate(source_copy.points):
        [_, idx, _] = pcd_tree.search_radius_vector_3d(
            point, search_voxel_size)
        if K is not None:
            idx = idx[:K]
        for j in idx:
            match_inds.append([i, j])
    return np.asarray(match_inds)

def downsample_point_cloud(xyzr, voxel_size=0.05):
    pcd = o3d.geometry.PointCloud()
    pcd.points = o3d.utility.Vector3dVector(xyzr[:, :3])
    pcd_ds, ds_trace, ds_ids = pcd.voxel_down_sample_and_trace(
        voxel_size, pcd.get_min_bound(), pcd.get_max_bound(), False)
    inv_ids = [ids[0] for ids in ds_ids]
    ds_intensities = np.asarray(xyzr[:, 3])[inv_ids]
    return np.hstack((pcd_ds.points, ds_intensities.reshape(-1, 1)))


def draw_registration_result(source, target, transformation):
    source_temp = copy.deepcopy(source)
    target_temp = copy.deepcopy(target)
    source_temp.paint_uniform_color([1, 0.706, 0])
    target_temp.paint_uniform_color([0, 0.651, 0.929])
    target_temp.transform(transformation)
    o3d.visualization.draw_geometries([source_temp, target_temp])

def o3dPCA(data, correlation=False, sort=True):
    average_data = np.mean(data,axis=0)       #求 NX3 向量的均值
    decentration_matrix = data - average_data   #去中心化
    H = np.dot(decentration_matrix.T,decentration_matrix)  #求解协方差矩阵 H
    eigenvectors,eigenvalues,eigenvectors_T = np.linalg.svd(H)    # SVD求解特征值、特征向量
    #covX = np.cov(decentration_matrix.T)   #计算协方差矩阵
    #featValue, featVec=  np.linalg.eig(covX)  #求解协方差矩阵的特征值和特征向量

    if sort:
        sort = eigenvalues.argsort()[::-1]      #降序排列
        eigenvalues = eigenvalues[sort]         #索引
        eigenvectors = eigenvectors[:, sort]
       # sort = featValue.argsort()[::-1]      #降序排列
       # featValue = featValue[sort]         #索引
       # featVec = featVec[:, sort]
    return eigenvalues, eigenvectors

def polygon(polygon_points):
    # 绘制顶点
    # polygon_points = np.array([[1, 0, 0], [0, 1, 0], [0, 0, 1], [0, 0, 5]])
    lines = [[0, 1], [1, 2], [2, 3], [3, 0]]  # 连接的顺序，封闭链接
    # 添加顶点，点云
    points_pcd = o3d.geometry.PointCloud()
    points_pcd.points = o3d.utility.Vector3dVector(polygon_points)
    points_pcd.paint_uniform_color([0, 0.3, 0])  # 点云颜色

    # 绘制线条
    lines_pcd = o3d.geometry.LineSet()
    lines_pcd.lines = o3d.utility.Vector2iVector(lines)
    lines_pcd.points = o3d.utility.Vector3dVector(polygon_points)

    return lines_pcd, points_pcd

def read_pcd(file_path):
    '''
        file_path: pcd file
        return : numpy
    '''
    pcd = o3d.io.read_point_cloud(file_path)
    # return np.asarray(pcd.points)
    return pcd

def rm_g(origin_pcd):
    _, inliers = origin_pcd.segment_plane(1, 3, 100)
    return origin_pcd.select_by_index(inliers, invert=True)

def rigid_transform_3D(A, B):
    assert len(A) == len(B)
    N = A.shape[0];
    mu_A = np.mean(A, axis=0)
    mu_B = np.mean(B, axis=0)

    AA = A - np.tile(mu_A, (N, 1))
    BB = B - np.tile(mu_B, (N, 1))
    H = AA.T @ BB

    U, S, Vt = np.linalg.svd(H)
    R = Vt.T @ U.T

    if np.linalg.det(R) < 0:
        print("Reflection detected")
        Vt[2, :] *= -1
        R = Vt.T @ U.T

    t = -R @ A.T + B.T

    return R, t
def transform(pts, trans):
    """
    Applies the SE3 transformations, support torch.Tensor and np.ndarry.  Equation: trans_pts = R @ pts + t
    Input
        - pts: [num_pts, 3] or [bs, num_pts, 3], pts to be transformed
        - trans: [4, 4] or [bs, 4, 4], SE3 transformation matrix
    Output
        - pts: [num_pts, 3] or [bs, num_pts, 3] transformed pts
    """
    if len(pts.shape) == 3:
        trans_pts = trans[:, :3, :3] @ pts.permute(0,2,1) + trans[:, :3, 3:4]
        return trans_pts.permute(0,2,1)
    else:
        trans_pts = trans[:3, :3] @ pts.T + trans[:3, 3:4]
        return trans_pts.T

def plot_corres(sraw, traw, skpts, tkpts, trans, thr, align=False):
    '''
    Args:
        sraw:     array  [P, 3]
        traw:     array  [Q, 3]
        skpts:    array  [N, 3]
        tkpts:    array  [N, 3]
        trans:    array  [4, 4]

    Returns:

    '''
    len = skpts.shape[0]
    t_skpts = transform(skpts, trans)
    mask = (np.sum((t_skpts - tkpts) ** 2, axis=-1) < thr ** 2)
    inlier_rate = mask.sum() / len
    colors = np.zeros((len, 3))
    colors[mask] = [0, 1, 0]
    colors[~mask] = [1, 0, 0]

    # visulization
    offset = 0
    offset = np.array([0, 0, offset])[None]

    if align is True:
        sraw = transform(sraw, trans)
        skpts = transform(skpts, trans)
    sraw_pcd = make_open3d_point_cloud(sraw, [227/255, 207/255, 87/255])
    # sraw_pcd = mesh_sphere(sraw_pcd, voxel_size=0.3)
    sraw_pcd.estimate_normals()
    traw_pcd = make_open3d_point_cloud(traw + offset, [0, 0.651, 0.929])
    # traw_pcd = mesh_sphere(traw_pcd, voxel_size=0.3)
    traw_pcd.estimate_normals()

    vertice = np.concatenate([skpts, tkpts + offset], axis=0)
    line = np.concatenate([np.arange(0, len)[:, None], np.arange(0, len)[:, None] + len], axis=-1)
    lines_pcd = plot_correspondences(vertice, line, colors)

    o3d.visualization.draw_geometries([sraw_pcd, traw_pcd, lines_pcd])
    # o3d.visualization.draw_geometries([sraw_pcd, traw_pcd, lines_pcd])
    return inlier_rate


def plot_correspondences(points, lines, color):
    '''
    Args:
        points:  initial point sets [2N, 3]
        lines:   indices of points  [N, 2]
        color:

    Returns:
    '''
    lines_pcd = o3d.geometry.LineSet()
    lines_pcd.lines = o3d.utility.Vector2iVector(lines)
    if color is not None:
        if len(color) == 3:
            color = np.repeat(np.array(color)[np.newaxis, ...], lines.shape[0], axis=0)
        lines_pcd.colors = o3d.utility.Vector3dVector(color)
    lines_pcd.points = o3d.utility.Vector3dVector(points)

    return lines_pcd

if __name__ == "__main__":
    ###########################1
    # vmax_ = 1
    # vmin_ = -1
    # uniform_data = np.random.rand(10, 10)*2-1  # 自定义数据
    # ax = sns.heatmap(uniform_data, vmin = vmin_, vmax = vmax_)
    # plt.show()
    #
    # U, sigma, VT = np.linalg.svd(uniform_data)
    # sigma[3:] = 0
    # # sigma = np.sqrt(sigma)
    # uniform_data = U @ np.diag(sigma) @ VT
    # bx = sns.heatmap(uniform_data, vmin = vmin_, vmax = vmax_)
    # plt.show()

    ###########################2
    a = read_pcd('/home/wangda/PROJECTS/Real_Time_Map_Merge/data/xijiao/6_b_pc.pcd')
    anp = np.array(a.points)

    w, v = PCA(anp)        # w为特征值 v为主方向
    point_cloud_vector1 = v[:, 0]*10   #点云主方向对应的向量，第一主成分
    point_cloud_vector2 = v[:, 1]*10  # 点云主方向对应的向量，第二主成分
    point_cloud_vector3 = v[:, 2]*10  # 点云主方向对应的向量，第三主成分

    n_z = v[:, 2].reshape(-1)
    n_z = np.array([[n_z[0],n_z[1],n_z[2]],[0,0,0]])
    n_g = np.array([[0,0,1],[0,0,0]])

    print(rigid_transform_3D(n_z,n_g))

    point_cloud_vector = v[:,0:2]  # 点云主方向与次方向
    print('the 1 orientation of this pointcloud is: ', point_cloud_vector1)
    print('the 2 orientation of this pointcloud is: ', point_cloud_vector2)
    print('the 3 orientation of this pointcloud is: ', point_cloud_vector3)

    #在原点云中画图
    point = [[0,0,0],point_cloud_vector1,point_cloud_vector2,point_cloud_vector3]  #画点：原点、第一主成分、第二主成分
    lines = [[0,1],[0,2],[0,3]]      #画出三点之间两两连线
    colors = [[1,0,0],[0,0,0],[0,1,0]]
    #构造open3d中的LineSet对象，用于主成分显示
    line_set = o3d.geometry.LineSet(points=o3d.utility.Vector3dVector(point),lines=o3d.utility.Vector2iVector(lines))
    line_set.colors = o3d.utility.Vector3dVector(colors)
    o3d.visualization.draw_geometries([a, line_set]) # 显示原始点云和PCA后的连线