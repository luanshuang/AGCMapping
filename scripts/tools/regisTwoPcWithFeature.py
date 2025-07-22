import faiss, copy
from tools.o3d_tools import *
from tools.pointcloud import *
#from tools.gridPointCloudDataStructure import GenerateSimilarPcBasedDistribution
from tools.uniformSamplePointCloud import UniformSamplePointCloud
from utils.misc_utils import Timer
from tools.metric import translation_error, rotation_error

def calTeAndRe(T1, T2):
    return translation_error(T1[:3, 3], T2[:3, 3]), rotation_error(T1[:3, :3], T2[:3, :3])

def samplePcByRatio(sourcePc, sourceFeature, sampleRatio):
    # Get the points as a numpy array
    tmp = np.arange(sourcePc.shape[0])
    # Shuffle the points
    np.random.shuffle(tmp)
    # Create a new point cloud with the shuffled points
    return sourcePc[tmp[:int(sampleRatio*sourcePc.shape[0])], :], sourceFeature[tmp[:int(sampleRatio*sourcePc.shape[0])], :]

def findGoodRegionByFeature(pc1, pc2, f1, f2):
    dim, measure = 32, faiss.METRIC_L2
    param = 'Flat'
    index = faiss.index_factory(dim, param, measure)

    index.add(f1)
    _, idx = index.search(f2, 1)

    index = faiss.index_factory(dim, param, measure)
    index.add(f2)
    _, idx_ = index.search(f1, 1)

    idx = idx.reshape(-1)
    idx_ = idx_.reshape(-1)

    equal_elements = np.equal(idx_[idx], np.arange(idx.shape[0]))
    equal_elements = equal_elements.astype(np.int8)


    # 1、之前的老方法，设置固定阈值
    diffPc2AndPc1_ = np.abs(pc2[:, 2] - pc1[idx][:, 2]) < 0.1

    # 2、用动态参数，后面的形式不变
    # delta_z = np.abs(pc2[:, 2] - pc1[idx][:, 2])
    # delta_z_average = np.average(delta_z)
    # w = np.exp(-delta_z_average)
    # diffPc2AndPc1_ = np.log(delta_z_average / (delta_z + 0.01) * w) > 0

    diffPc2AndPc1_ = diffPc2AndPc1_.astype(np.int8)
    diffPc2AndPc1 = diffPc2AndPc1_ + equal_elements
    equal_indices = np.nonzero(diffPc2AndPc1 > 1)[0]

    f1_index = idx[equal_indices]
    f2_index = equal_indices

    f1_index = np.unique(np.array(f1_index))
    pc1 = pc1[f1_index]
    pc2 = pc2[f2_index]
    f1 = f1[f1_index]
    f2 = f2[f2_index]
    return pc1, pc2, f1, f2

def findGoodRegionByFeatureGpu(pc1, pc2, f1, f2):

    res = faiss.StandardGpuResources() # use a single GPU
    d = 32
    index_flat = faiss.IndexFlatL2(d) # build a flat (CPU) index

    gpu_index_flat = faiss.index_cpu_to_gpu(res, 0, index_flat) # make it into a gpu index

    gpu_index_flat.add(f1)  # add vectors to the index
    # print(gpu_index_flat.ntotal)

    k = 1  # we want to see 4 nearest neighbors
    _, idx = gpu_index_flat.search(f2, k)  # actual search

    gpu_index_flat = faiss.index_cpu_to_gpu(res, 0, index_flat) # make it into a gpu index

    gpu_index_flat.add(f2)  # add vectors to the index
    # print(gpu_index_flat.ntotal)

    k = 1  # we want to see 4 nearest neighbors
    _, idx_ = gpu_index_flat.search(f1, k)  # actual search

    idx = idx.reshape(-1)
    idx_ = idx_.reshape(-1)

    equal_elements = np.equal(idx_[idx], np.arange(idx.shape[0]))
    equal_elements = equal_elements.astype(np.int8)


    # 1、之前的老方法，设置固定阈值
    diffPc2AndPc1_ = np.abs(pc2[:, 2] - pc1[idx][:, 2]) < 0.5 # 0.1

    # 2、用动态参数，后面的形式不变
    # delta_z = np.abs(pc2[:, 2] - pc1[idx][:, 2])
    # delta_z_average = np.average(delta_z)
    # w = np.exp(-delta_z_average)
    # diffPc2AndPc1_ = np.log(delta_z_average / (delta_z + 0.01) * w) > 0

    diffPc2AndPc1_ = diffPc2AndPc1_.astype(np.int8)
    diffPc2AndPc1 = diffPc2AndPc1_ + equal_elements
    equal_indices = np.nonzero(diffPc2AndPc1 > 1)[0]

    f1_index = idx[equal_indices]
    f2_index = equal_indices

    f1_index = np.unique(np.array(f1_index))
    pc1 = pc1[f1_index]
    pc2 = pc2[f2_index]
    f1 = f1[f1_index]
    f2 = f2[f2_index]
    return pc1, pc2, f1, f2

def newMethodFromMergeWildPc(pc1, f1, pc2, f2, new_pc1, new_pc2):
    pc1, f1 = samplePcByRatio(pc1, f1, 0.3)
    pc2, f2 = samplePcByRatio(pc2, f2, 0.3)

    # 根据特征找合适的区域
    pc1, pc2, f1, f2 = findGoodRegionByFeature(pc1, pc2, f1, f2)

    pc1 = make_open3d_point_cloud(pc1)
    pc2 = make_open3d_point_cloud(pc2)

    ransac_result = o3d.pipelines.registration.registration_fgr_based_on_feature_matching(
        pc1,
        pc2,
        make_open3d_feature_from_numpy(f1),
        make_open3d_feature_from_numpy(f2),
    )

    pc1_new_index = []
    pc2_new_index = []
    pc1_np = np.array(pc1.points)
    pc2_np = np.array(pc2.points)

    dim, measure = 3, faiss.METRIC_L2
    param = 'Flat'

    k = 20 # k
    dis_sqrt = 1

    index = faiss.index_factory(dim, param, measure)
    index.add(new_pc1)
    _, idx = index.search(pc1_np, k)
    idx = idx.reshape(-1)

    arr = np.arange(0, pc1_np.shape[0]).reshape(-1, 1)
    arr_copy = np.tile(arr, (1, k)).reshape(-1)

    diffMatrix = np.sum(np.square(pc1_np[arr_copy] - new_pc1[idx]), axis=1)
    pc1_new_index = np.nonzero(diffMatrix < dis_sqrt)[0]
    flatIndex = idx[pc1_new_index]
    flatIndex = np.unique(flatIndex)
    new_pc1 = new_pc1[flatIndex]

    index = faiss.index_factory(dim, param, measure)
    index.add(new_pc2)
    _, idx = index.search(pc2_np, k)
    idx = idx.reshape(-1)

    arr = np.arange(0, pc2_np.shape[0]).reshape(-1, 1)
    arr_copy = np.tile(arr, (1, k)).reshape(-1)

    diffMatrix = np.sum(np.square(pc2_np[arr_copy] - new_pc2[idx]), axis=1)
    pc2_new_index = np.nonzero(diffMatrix < dis_sqrt)[0]
    flatIndex = idx[pc2_new_index]
    flatIndex = np.unique(flatIndex)
    new_pc2 = new_pc2[flatIndex]

    new_pc1 = make_open3d_point_cloud(new_pc1)
    new_pc2 = make_open3d_point_cloud(new_pc2)

    # 根据特征匹配完毕后再根据几何信息进行校准
    ransac_result = o3d.pipelines.registration.registration_icp(  # 很快
        new_pc1,
        new_pc2,
        0.4,
        ransac_result.transformation,
        o3d.pipelines.registration.TransformationEstimationPointToPoint(),
        o3d.pipelines.registration.ICPConvergenceCriteria(max_iteration=300))
    # pc1.transform(ransac_result.transformation)
    return ransac_result.transformation

def newMethodFromMergeWildPc1(pc1, f1, pc2, f2, new_pc1, new_pc2):
    pc1, f1 = samplePcByRatio(pc1, f1, 0.1)
    pc2, f2 = samplePcByRatio(pc2, f2, 0.1)

    # 根据特征找合适的区域
    pc1, pc2, f1, f2 = findGoodRegionByFeature(pc1, pc2, f1, f2)

    pc1 = make_open3d_point_cloud(pc1)
    pc2 = make_open3d_point_cloud(pc2)

    ransac_result = o3d.pipelines.registration.registration_fgr_based_on_feature_matching(
        pc1,
        pc2,
        make_open3d_feature_from_numpy(f1),
        make_open3d_feature_from_numpy(f2),
    )

    pc1_new_index = []
    pc2_new_index = []

    dim, measure = 3, faiss.METRIC_L2
    param = 'Flat'

    index = faiss.index_factory(dim, param, measure)
    index.add(np.array(pc1.points))
    _, idx = index.search(new_pc1, 1)
    idx = idx.reshape(-1)

    diffMatrix = np.sum(np.square(np.array(pc1.points)[idx] - new_pc1), axis=1)
    pc1_new_index = np.nonzero(diffMatrix < 0.25)[0]

    index = faiss.index_factory(dim, param, measure)
    index.add(np.array(pc2.points))
    _, idx = index.search(new_pc2, 1)
    idx = idx.reshape(-1)

    diffMatrix = np.sum(np.square(np.array(pc2.points)[idx] - new_pc2), axis=1)
    pc2_new_index = np.nonzero(diffMatrix < 0.25)[0]

    pc1_new_index = np.unique(pc1_new_index)
    pc2_new_index = np.unique(pc2_new_index)

    new_pc1 = new_pc1[pc1_new_index]
    new_pc2 = new_pc2[pc2_new_index]

    new_pc1 = make_open3d_point_cloud(new_pc1)
    new_pc2 = make_open3d_point_cloud(new_pc2)

    # 根据特征匹配完毕后再根据几何信息进行校准
    ransac_result = o3d.pipelines.registration.registration_icp(  # 很快
        new_pc1,
        new_pc2,
        0.4,
        ransac_result.transformation,
        o3d.pipelines.registration.TransformationEstimationPointToPoint(),
        o3d.pipelines.registration.ICPConvergenceCriteria(max_iteration=300))
    # pc1.transform(ransac_result.transformation)
    return ransac_result.transformation

def differentSparsityPCRegistration(pc1, f1, pc2, f2, new_pc1, new_pc2, voxelSize1 = 0.7, voxelSize2 = 0.4, gridSize = 2, gt = 1):

    # pc1, f1 = samplePcByRatio(pc1, f1, 0.3) # 不随机采样后效果很好 为什么是d=40最好
    # pc2, f2 = samplePcByRatio(pc2, f2, 0.3)
    timeDebug = False

    timer_ = Timer()
    timer_.tic()
    pc1Index, pc2Index = UniformSamplePointCloud(pc1, pc2, 0.4)
    if timeDebug:
        print('\n', timer_.toc())

    pc1, f1 = pc1[pc1Index], f1[pc1Index]
    pc2, f2 = pc2[pc2Index], f2[pc2Index]

    # 根据特征找合适的区域
    timer_.tic()
    pc1, pc2, f1, f2 = findGoodRegionByFeatureGpu(pc1, pc2, f1, f2)

    if timeDebug:
        print('\n', timer_.toc())

    pc1 = make_open3d_point_cloud(pc1)
    pc2 = make_open3d_point_cloud(pc2)

    # 在此之前先扩张，要不然点的数量太少了
    timer_.tic()
    ransac_result = o3d.pipelines.registration.registration_fgr_based_on_feature_matching(
        pc1,
        pc2,
        make_open3d_feature_from_numpy(f1),
        make_open3d_feature_from_numpy(f2),
    )
    if timeDebug:
        print('\n', timer_.toc())

    pc1_new_index = []
    pc2_new_index = []
    pc1_np = np.array(pc1.points).astype(np.float32)
    pc2_np = np.array(pc2.points).astype(np.float32)

    dim, measure = 3, faiss.METRIC_L2
    param = 'Flat'

    timer_.tic() # GPU 加速也没问题，似乎不用GPU加速？，先这样吧
    k = 50  # 50
    dis_sqrt = 16 # 16

    res = faiss.StandardGpuResources() # use a single GPU ！！！！

    d = 3
    index_flat = faiss.IndexFlatL2(d) # build a flat (CPU) index
    gpu_index_flat = faiss.index_cpu_to_gpu(res, 0, index_flat) # make it into a gpu index
    gpu_index_flat.add(new_pc1.astype(np.float32))  # add vectors to the index
    _, idx = gpu_index_flat.search(pc1_np, k)  # actual search

    # index = faiss.index_factory(dim, param, measure)
    # index.add(new_pc1)
    # _, idx = index.search(pc1_np, k)
    idx = idx.reshape(-1)

    arr = np.arange(0, pc1_np.shape[0]).reshape(-1, 1)
    arr_copy = np.tile(arr, (1, k)).reshape(-1)

    diffMatrix = np.sum(np.square(pc1_np[arr_copy] - new_pc1[idx]), axis=1)
    pc1_new_index = np.nonzero(diffMatrix < dis_sqrt)[0]
    flatIndex = idx[pc1_new_index]
    flatIndex = np.unique(flatIndex)
    new_pc1 = new_pc1[flatIndex]

    gpu_index_flat = faiss.index_cpu_to_gpu(res, 0, index_flat) # make it into a gpu index
    gpu_index_flat.add(new_pc2.astype(np.float32))  # add vectors to the index
    _, idx = gpu_index_flat.search(pc2_np, k)  # actual search

    # index = faiss.index_factory(dim, param, measure)
    # index.add(new_pc2)
    # _, idx = index.search(pc2_np, k)
    idx = idx.reshape(-1)

    arr = np.arange(0, pc2_np.shape[0]).reshape(-1, 1)
    arr_copy = np.tile(arr, (1, k)).reshape(-1)

    diffMatrix = np.sum(np.square(pc2_np[arr_copy] - new_pc2[idx]), axis=1)
    pc2_new_index = np.nonzero(diffMatrix < dis_sqrt)[0]
    flatIndex = idx[pc2_new_index]
    flatIndex = np.unique(flatIndex)
    new_pc2 = new_pc2[flatIndex]
    if timeDebug:
        print('\n', timer_.toc())

    # 先扩展在做ransac_feature based，要不然点的数量太少了
    # ransac_result = o3d.pipelines.registration.registration_fgr_based_on_feature_matching(
    #     make_open3d_point_cloud(new_pc1),
    #     make_open3d_point_cloud(new_pc2),
    #     make_open3d_feature_from_numpy(f1),
    #     make_open3d_feature_from_numpy(f2),
    # )
    if timeDebug:
        print('\n', timer_.toc())

    # calTeAndRe(gt, ransac_result.transformation)
    # 根据特征匹配完毕后再根据几何信息进行校准
    timer_.tic()
    ransac_result = o3d.pipelines.registration.registration_icp(  # 很快
        make_open3d_point_cloud(new_pc1),
        make_open3d_point_cloud(new_pc2),
        voxelSize1,
        ransac_result.transformation,
        o3d.pipelines.registration.TransformationEstimationPointToPoint(),
        o3d.pipelines.registration.ICPConvergenceCriteria(max_iteration=300))
    if timeDebug:
        print('\n', timer_.toc())


    # 稀疏程度不同的点云，不管是什么方法，不适配的原因是只依靠点-点之间的匹配结果做配准。现在把分布信息考虑进来
    # 粗配准结果，分析点云中的分布情况，先考虑简单的情况，分析点云中点的数量、主成分分析。

    timer_.tic() #
    new_pc1, new_pc2 = GenerateSimilarPcBasedDistribution(
        np.asarray(make_open3d_point_cloud(new_pc1).transform(ransac_result.transformation).points),
        new_pc2,
        gridSize = gridSize)
    if timeDebug:
        print('\n', timer_.toc())

    timer_.tic()
    ransac_result = o3d.pipelines.registration.registration_icp(  # 很快
        make_open3d_point_cloud(np.asarray(make_open3d_point_cloud(new_pc1).transform(np.linalg.inv(ransac_result.transformation)).points)),
        make_open3d_point_cloud(new_pc2),
        voxelSize2,
        ransac_result.transformation,
        o3d.pipelines.registration.TransformationEstimationPointToPoint(),
        o3d.pipelines.registration.ICPConvergenceCriteria(max_iteration=300))
    if timeDebug:
        print('\n', timer_.toc())

    return ransac_result.transformation


def tmpCodeTestIcpAndGICP(pc1, f1, pc2, f2, new_pc1, new_pc2, disThres_):

    copyPc1 = copy.deepcopy(pc1)
    copyPc2 = copy.deepcopy(pc2)

    pc1, f1 = samplePcByRatio(pc1, f1, 0.3)
    pc2, f2 = samplePcByRatio(pc2, f2, 0.3)

    # 根据特征找合适的区域
    # pc1, pc2, f1, f2 = findGoodRegionByFeature(pc1, pc2, f1, f2)

    pc1 = make_open3d_point_cloud(pc1)
    pc2 = make_open3d_point_cloud(pc2)

    ransac_result = o3d.pipelines.registration.registration_fgr_based_on_feature_matching(
        pc1,
        pc2,
        make_open3d_feature_from_numpy(f1),
        make_open3d_feature_from_numpy(f2),
    )

    # pc1_new_index = []
    # pc2_new_index = []
    # pc1_np = np.array(pc1.points)
    # pc2_np = np.array(pc2.points)
    #
    # dim, measure = 3, faiss.METRIC_L2
    # param = 'Flat'
    #
    # k = 20 # k
    # dis_sqrt = 9
    #
    # index = faiss.index_factory(dim, param, measure)
    # index.add(new_pc1)
    # _, idx = index.search(pc1_np, k)
    # idx = idx.reshape(-1)
    #
    # arr = np.arange(0, pc1_np.shape[0]).reshape(-1, 1)
    # arr_copy = np.tile(arr, (1, k)).reshape(-1)
    #
    # diffMatrix = np.sum(np.square(pc1_np[arr_copy] - new_pc1[idx]), axis=1)
    # pc1_new_index = np.nonzero(diffMatrix < dis_sqrt)[0]
    # flatIndex = idx[pc1_new_index]
    # flatIndex = np.unique(flatIndex)
    # new_pc1 = new_pc1[flatIndex]
    #
    # index = faiss.index_factory(dim, param, measure)
    # index.add(new_pc2)
    # _, idx = index.search(pc2_np, k)
    # idx = idx.reshape(-1)
    #
    # arr = np.arange(0, pc2_np.shape[0]).reshape(-1, 1)
    # arr_copy = np.tile(arr, (1, k)).reshape(-1)
    #
    # diffMatrix = np.sum(np.square(pc2_np[arr_copy] - new_pc2[idx]), axis=1)
    # pc2_new_index = np.nonzero(diffMatrix < dis_sqrt)[0]
    # flatIndex = idx[pc2_new_index]
    # flatIndex = np.unique(flatIndex)
    # new_pc2 = new_pc2[flatIndex]
    #
    # # 根据特征匹配完毕后再根据几何信息进行校准
    # ransac_result = o3d.pipelines.registration.registration_icp(  # 很快
    #     make_open3d_point_cloud(new_pc1),
    #     make_open3d_point_cloud(new_pc2),
    #     0.4,
    #     ransac_result.transformation,
    #     o3d.pipelines.registration.TransformationEstimationPointToPoint(),
    #     o3d.pipelines.registration.ICPConvergenceCriteria(max_iteration=300))

    # 稀疏程度不同的点云，不管是什么方法，不适配的原因是只依靠点-点之间的匹配结果做配准。现在把分布信息考虑进来
    # 粗配准结果，分析点云中的分布情况，先考虑简单的情况，分析点云中点的数量、主成分分析。
    # new_pc1, new_pc2 = GenerateSimilarPcBasedDistribution(
    #     np.asarray(make_open3d_point_cloud(new_pc1).transform(ransac_result.transformation).points),
    #     new_pc2,
    #     gridSize=1,
    #     disThres=disThres_)

    tmpCopyPc1 = make_open3d_point_cloud(copyPc1)
    tmpCopyPc2 = make_open3d_point_cloud(copyPc2)

    tmpCopyPc1.estimate_normals(search_param=o3d.geometry.KDTreeSearchParamHybrid(radius=1, max_nn=30))
    tmpCopyPc2.estimate_normals(search_param=o3d.geometry.KDTreeSearchParamHybrid(radius=1, max_nn=30))

    ransac_result = o3d.pipelines.registration.registration_icp(  # 很快
        tmpCopyPc1,
        tmpCopyPc2,
        0.2,
        ransac_result.transformation,
        o3d.pipelines.registration.TransformationEstimationPointToPlane(),
        o3d.pipelines.registration.ICPConvergenceCriteria(max_iteration=300))

    # ransac_result = o3d.pipelines.registration.registration_icp(  # 很快
    #     make_open3d_point_cloud(np.asarray(make_open3d_point_cloud(new_pc1).transform(np.linalg.inv(ransac_result.transformation)).points)),
    #     make_open3d_point_cloud(new_pc2),
    #     0.2,
    #     ransac_result.transformation,
    #     o3d.pipelines.registration.TransformationEstimationPointToPoint(),
    #     o3d.pipelines.registration.ICPConvergenceCriteria(max_iteration=300))
    return ransac_result.transformation
