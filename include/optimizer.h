#ifndef OPTIMIZER_H
#define OPTIMIZER_H
#include <Eigen/Dense>
#include <gtsam/nonlinear/ISAM2.h>
#include <gtsam/nonlinear/LevenbergMarquardtOptimizer.h>
#include <gtsam/nonlinear/NonlinearFactorGraph.h>
#include <gtsam/nonlinear/Values.h>
#include <gtsam/inference/Symbol.h>
#include <gtsam/geometry/Pose3.h>
#include <gtsam/slam/PriorFactor.h>
#include <gtsam/slam/BetweenFactor.h>
#include <memory>
#include <utility.h>
#include <string>
#include <unordered_map>
using namespace gtsam;
typedef std::string string;
class optimizer
{
private:
    std::shared_ptr<ISAM2> isam2_;
    std::shared_ptr<LevenbergMarquardtOptimizer> lmo_;
    NonlinearFactorGraph gtsam_graph;
    gtsam::Values initialEstimate;

    noiseModel::Diagonal::shared_ptr PriorNoise_;
    noiseModel::Diagonal::shared_ptr OdomNoise_;
    noiseModel::Base::shared_ptr RobustLoopNoise_;
    noiseModel::Base::shared_ptr WeakPriorNoise_;
    noiseModel::Isotropic::shared_ptr IsotropicOdomNoise_;
    noiseModel::Isotropic::shared_ptr IsotropicLoopNoise_;
    // gtsam优化结果采纳阈值
    double PriorNoiseScore;
    double WeakPriorNoiseScore;
    double LoopNoiseScore;
    double OdomNoiseScore;
    double Huber_delta;
    string pose_save_dir;
    std::mutex initialEstimate_mtx;
    std::mutex gtsam_graph_mtx;
    std::mutex mtx;

    Eigen::Matrix4f global_T;
    bool update_initialEstimate_uav;
    std::unordered_map<gtsam::Key, double> keyTimestampMap;
    std::unordered_map<gtsam::Key, Eigen::Matrix4f> scene2odomMap;
public:
    gtsam::Values isamCurrentEstimate;
    
    optimizer(OptimizerCfg& optimizer_cfg);
    ~optimizer();
    gtsam::Pose3 toGtsamPose(const Pose3F& pose);
    gtsam::Pose3 toGtsamPose(const Pose6F &pose);
    gtsam::Pose3 toGtsamPose(const Eigen::Matrix4f &matrix);
    // void add_odom_factor(int geneous, int idx_from, int idx_to, const Eigen::Matrix4f &pose_from, const Eigen::Matrix4f &pose_to);
    void add_odom_factor(int geneous, int idx_from, int idx_to, const Pose6F &pose_from, const Pose6F &pose_to, const Eigen::Matrix4f &scene2odom);
    void add_loop_edge(int geneous_from, int scene_idx_from, int key_idx_from, int geneous_to, int scene_idx_to, int key_idx_to, const Eigen::Matrix4f &transform, const Eigen::Matrix4f& check_T);
    void LM_Optimize();
    void isamUpdate(int graphUpdateTimes);
    Eigen::Matrix4d pose3ToEigen(const gtsam::Pose3& pose);
    void load_gtsam_poses();
};
extern std::shared_ptr<optimizer> global_optimizer_;
#endif // OPTIMIZER_H
