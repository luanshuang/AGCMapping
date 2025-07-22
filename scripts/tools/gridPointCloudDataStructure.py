import numpy as np
#from utils.distributionSample.build import distributionSample
from tools.plot_tools import plot2DArray
import matplotlib.pyplot as plt
from scipy.stats import norm

class gridPC:
    def __init__(self, pc_):
        self.pc = [pc_]  # 保存了点
        self.distribution = 0  # 分布信息
        pass
    def add(self, pc_):
        self.pc.append(pc_)
    def calculateDis(self):
        self.distribution = len(self.pc)

def convertPointToGrid(pc, pcMin, pcMax, grid_size = 1):
    # grid_size = 1米，栅格的尺寸
    gridPcHash = {}
    pcGridIndex = np.floor_divide(pc - np.array([pcMin[0], pcMin[1], pcMin[2]]), grid_size).astype(np.int16)
    # 编码
    encoder = [p[0] * 1000000 + p[1] * 1000 + p[2] for p in pcGridIndex] # %1000 是 z，int( / 1000) % 1000 是 y，int( / 1000000) % 1000000 是 x
    # 解码
    pcGirdIndex = [[int(e / 1000000) % 1000000, int(e / 1000) % 1000, int(e % 1000)] for e in encoder]
    for i, p in enumerate(encoder):
        # 对坐标进行编码
        if p in gridPcHash:
            gridPcHash[p].add(pc[i])
        else:
            gridPcHash[p] = gridPC(pc[i])
    return gridPcHash

def compareTwoPcGrid(pc1, pc2):
    pcList1 = list(pc1.keys())
    pcList2 = list(pc2.keys())
    common_elements = set(pcList1) & set(pcList2)
    return common_elements

# def GenerateSimilarPcBasedDistribution(pc1, pc2, gridSize = 1):
#     pc1And2 = np.concatenate([pc1, pc2], axis = 0)
#     pc1And2Min = np.min(pc1And2, axis = 0)
#     pc1And2Max = np.max(pc1And2, axis = 0)
#
#
#     (pc1_, pc2_) = distributionSample.distributionSample(pc1, pc2, pc1And2Min, pc1And2Max, gridSize)
#     return pc1_, pc2_

    # 已经将下面的代码优化了
    # 对每个点云生成哈希表
    # Pc1Grid = convertPointToGrid(pc1, pc1And2Min, pc1And2Max, gridSize)
    # Pc2Grid = convertPointToGrid(pc2, pc1And2Min, pc1And2Max, gridSize)
    #
    # # 找两个集合中的交集
    # intersection = compareTwoPcGrid(Pc1Grid, Pc2Grid)
    #
    # # 要保存的点云
    # savePc1 = []
    # savePc2 = []
    #
    # # Debug: 查看下点云分布的情况
    # plot_y = [0] * 50
    # plot_x = np.arange(0, 50, 1)
    # plotCount = []
    # # 对于交集中对应的每个grid来说
    # for i in intersection:
    #     grid1 = Pc1Grid[i]
    #     grid2 = Pc2Grid[i]
    #     # 计算每个栅格内点云的分布信息
    #     grid1.calculateDis()
    #     grid2.calculateDis()
    #     # 比较点云的分布信息
    #     if abs(grid1.distribution - grid2.distribution) < disThres:
    #         savePc1.append(grid1.pc)
    #         savePc2.append(grid2.pc)
    #     # Debug: 查看下点云分的情况
    #     dis_ = abs(grid1.distribution - grid2.distribution)
    #     if dis_ > 49:
    #         dis_ = 49
    #     plot_y[dis_] += 1
    #     plotCount.append(dis_)

    # 置信度和置信区间 https://zhuanlan.zhihu.com/p/133720238
    # 置信区间展现的是这个参数的真实值有一定概率落在测量结果的周围的程度
    # 将数据做成正态分布的图
    # plotCount = np.array(plotCount)
    # # 计算均值和标准差
    # mean_value = np.mean(plotCount)
    # std_deviation = np.std(plotCount)
    # # 生成正态分布曲线的数据
    # x = np.linspace(min(plotCount), max(plotCount), 100)
    # normal_distribution = norm.pdf(x, mean_value, std_deviation)
    # # 绘制直方图
    # plt.hist(plotCount, bins=20, density=True, alpha=0.7, color='b', label='Histogram')
    # # 绘制正态分布曲线
    # plt.plot(x, normal_distribution, 'k', linewidth=2, label='Normal Distribution')
    # # 添加标签和标题
    # plt.title("Histogram and Normal Distribution of the Array")
    # plt.xlabel("Value")
    # plt.ylabel("Density")
    # # 显示图例
    # plt.legend()
    # # 显示图形
    # plt.show()

    # 另一种分布图
    # sum_ = sum(plot_y)
    # plot_y = [tmp_/sum_ for tmp_ in plot_y] # 计算一下均值和方差然后按照3thegma
    # plot2DArray(plot_x.reshape(-1), np.array(plot_y).reshape(1, -

    # return np.concatenate(savePc1), np.concatenate(savePc2)

if __name__ == '__main__':
    # 模拟数据
    testPc1 = np.random.random([50, 3])
    testPc2 = np.random.random([50, 3])
    gridSize = 0.3

    savePc1, savePc2 = GenerateSimilarPcBasedDistribution(testPc1, testPc2, gridSize)

    print(savePc1)
    print(savePc2)
