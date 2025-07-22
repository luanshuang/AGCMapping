#ifndef TCF_H
#define TCF_H
#include <pcl/point_cloud.h>
#include <pcl/point_types.h>
#include <pcl/filters/voxel_grid.h>
#include <pcl/filters/random_sample.h>
#include <Eigen/Core>
#include <Eigen/Dense>
#include <pcl/search/kdtree.h>

// ransac
#define RansacN1 0
#define RansacN2 0
#define RansacN3 0

// point cloud
typedef pcl::PointCloud<pcl::PointXYZ> PointCloud;
typedef pcl::PointCloud<pcl::PointXYZ>::Ptr CloudPtr;

// eigen matrix
// Mat<type><rows><cols>, D:dynamic
typedef Eigen::Matrix<float, 6, Eigen::Dynamic> Matf6D;
typedef Eigen::Matrix<float, 3, Eigen::Dynamic> Matf3D;
typedef Eigen::Matrix<float, Eigen::Dynamic, 3> MatfD3;
typedef Eigen::Matrix<int, 1, Eigen::Dynamic> Mati1D;
typedef Eigen::Matrix<float, 1, Eigen::Dynamic> Matf1D;

// Random downsample the point cloud
void randomSampleCloud(const CloudPtr& cloud_in, CloudPtr& cloud_out,  int N);

// Voxel downsample the point cloud
void voxelSampleCloud(const CloudPtr& cloud_in, CloudPtr& cloud_out, const float leaf);

// Estimate the resolution of the point cloud
float pcResolution(CloudPtr& cloud);

// Dynamic float N*3-type matrix into point cloud 
void matrixN3toCloud(const MatfD3& mat, CloudPtr& cloud);

// Estimate registraiton error
std::pair<double, double> computeTransError(const Eigen::Matrix4f& trans, const Eigen::Matrix4f& gt);

// One-point RANSAC
Matf6D ransac1Pt(Matf6D& x, float t);
Mati1D getNonZeroColumnIndicesFromRowVector(const Mati1D& flags);
void computeDistanceMatrix(const Matf3D& data, Eigen::MatrixXf& dist_matrix);
void sortRowVectorDescending(const Mati1D& data, std::vector<int>& sorted_column_indices);

// Two-point RANSAC
Matf6D ransac2Pt(Matf6D& x, float t);

// Three-point RANSAC
Eigen::Matrix4f ransac3Pt(const Matf6D& x, int s, float t);
bool isDegenerate(const Eigen::Matrix<float, 6, 3>& x);
bool iscolinear(const Eigen::Matrix<float, 3, 1>& p1, const Eigen::Matrix<float, 3, 1>& p2,
    const Eigen::Matrix<float, 3, 1>& p3);
Eigen::Matrix4f rigidMotion(const Matf3D& A, const Matf3D& B);
Mati1D dist3d(const Eigen::Matrix4f& trans, const Matf6D& x, const float t);

Eigen::Matrix4f saCauchyIRLSRigidModel(const Matf3D& src, const Matf3D& dst, const float& tau);
Eigen::Matrix4f rigidTrans(const Matf3D& A, const Matf3D& B, Eigen::MatrixXf& weights);

Eigen::Matrix4f twoStageConsensusFilter(MatfD3& match_1, MatfD3& match_2, float t);

#endif