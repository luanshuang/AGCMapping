import numpy as np
#from utils.uniformSample.build import uniformSample
class uniformSampleDataStructure:
    def __init__(self, index_):
        self.index = [index_]  # 保存了点
    def add(self, index_):
        self.index.append(index_)

def convertPointToGrid(pc, pcMin, grid_size = 1):
    # grid_size = 1米，栅格的尺寸
    gridPcHash = {}
    pcGridIndex = np.floor_divide(pc - np.array([pcMin[0], pcMin[1], pcMin[2]]), grid_size).astype(np.int16)
    # 编码
    encoder = [p[0] * 1000000 + p[1] * 1000 + p[2] for p in pcGridIndex] # %1000 是 z，int( / 1000) % 1000 是 y，int( / 1000000) % 1000000 是 x
    # 解码
    # pcGirdIndex = [[int(e / 1000000) % 1000000, int(e / 1000) % 1000, int(e % 1000)] for e in encoder]
    for i, p in enumerate(encoder):
        # 对坐标进行编码
        if p in gridPcHash:
            gridPcHash[p].add(i)
        else:
            gridPcHash[p] = uniformSampleDataStructure(i)
    return gridPcHash

def UniformSamplePointCloud(pc1, pc2, gridSize = 1):
    # 对每个点云生成哈希表
    # pc1And2 = np.concatenate([pc1, pc2], axis = 0)
    # pc1And2Min = np.min(pc1And2, axis = 0)
    #
    # pc1Grid = convertPointToGrid(pc1, pc1And2Min, gridSize)
    # pc2Grid = convertPointToGrid(pc2, pc1And2Min, gridSize)
    #
    # retUniformSamplePc1Index = []
    # retUniformSamplePc2Index = []
    #
    # for pc1_ in pc1Grid:
    #     retUniformSamplePc1Index.append(pc1Grid[pc1_].index[0])
    #
    # for pc2_ in pc2Grid:
    #     retUniformSamplePc2Index.append(pc2Grid[pc2_].index[0])

    # 把上面的代码用C++优化了一下
    pc1Min = np.min(pc1, axis = 0).astype(np.float32)
    pc1Max = np.max(pc1, axis = 0).astype(np.float32)
    # pc1GridIndex = np.floor_divide(pc1 - np.array([pc1Min[0], pc1Min[1], pc1Min[2]]), gridSize).astype(np.int32)
    retUniformSamplePc1Index = uniformSample.uniformSample(pc1, pc1Min, pc1Max, gridSize)

    pc2Min = np.min(pc2, axis = 0).astype(np.float32)
    pc2Max = np.max(pc2, axis = 0).astype(np.float32)
    # pc2GridIndex = np.floor_divide(pc2 - np.array([pc2Min[0], pc2Min[1], pc2Min[2]]), gridSize).astype(np.int32)
    retUniformSamplePc2Index = uniformSample.uniformSample(pc2, pc2Min, pc2Max, gridSize)

    return retUniformSamplePc1Index, retUniformSamplePc2Index

if __name__ == '__main__':
    # 模拟数据
    testPc1 = np.random.random([50, 3])
    testPc2 = np.random.random([50, 3])
    gridSize = 0.5

    retUniformSamplePc1Index, retUniformSamplePc2Index = UniformSamplePointCloud(testPc1, testPc2, gridSize)

    testUniformSamplePc1 = testPc1[retUniformSamplePc1Index]
    testUniformSamplePc2 = testPc2[retUniformSamplePc2Index]

    pass