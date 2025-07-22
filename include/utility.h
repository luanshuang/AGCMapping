#ifndef SCENE_H
#define SCENE_H
#include <pcl/point_cloud.h>
#include <pcl/point_types.h>
#include <pcl_ros/point_cloud.h>
#include <pcl/conversions.h>
#define UAV_GENEOUS 0
#define OMNI_GENEOUS 1

typedef pcl::PointXYZ PointType;
typedef pcl::PointCloud<PointType> PointCloud;
typedef PointCloud::Ptr CloudPtr;
typedef std::string string;
extern std::ofstream outFile_log;
extern std::ofstream loop_trans_log;
extern std::ofstream frame_id_log;
struct EIGEN_ALIGN16 Corr {
    float corr[6];  
    EIGEN_MAKE_ALIGNED_OPERATOR_NEW
};  // 16字节对齐，确保与 PCL 和 Eigen 兼容

POINT_CLOUD_REGISTER_POINT_STRUCT(Corr,
                                  (float[6], corr, corr)
)
struct EIGEN_ALIGN16 Tran {
    float tran[4];  
    EIGEN_MAKE_ALIGNED_OPERATOR_NEW
};  // 16字节对齐，确保与 PCL 和 Eigen 兼容

POINT_CLOUD_REGISTER_POINT_STRUCT(Tran,
                                  (float[4], tran, tran)
)

struct Pose7F{
    float x;
    float y;
    float z;
    float qx;
    float qy;
    float qz;
    float qw;
    double timestamp;
};
struct Pose6F{
    float x;
    float y;
    float z;
    float roll;
    float pitch;
    float yaw;
    double timestamp;
};

struct Pose3F{
    float x;
    float y;
    float z;
    double timestamp;
};

struct Scene
{
    CloudPtr Scene_pc_ = CloudPtr(new PointCloud);
    CloudPtr dense_pc_ = CloudPtr(new PointCloud);
    // Pose7F odom_pose;
    Eigen::Matrix4f scene_pose;
    // Eigen::Matrix4f scene_to_odom;
    // Pose3F odom3f;
    // Pose6F scene_pose;
    //std::shared_ptr<pcl::PointCloud<FEATURE>> feature_;
    CloudPtr sparse_pc_ = CloudPtr(new PointCloud);
    int keyframe_idx;
    int frame_id;
    int scene_idx;
    int geneous;

    double timestamp;
};
struct SceneCfg{
    string sub_lidar_topic;
    string sub_odom_topic;
    string pub_scene_topic;
    string pub_odom_topic;
    int queue_length; 
    int geneous;
    double radius;
    float init_z;
    float DownSampleSize_xy;
    float DownSampleSize_z;
    float blind;
    bool ground_remove;
    int groud_remove_th;
    float groud_remove_resolution;
    float sample_dis;
    bool Scene_circle;
    bool data_save_en;
    string data_save_dir;
};
struct MatchCfg{
    SceneCfg uav_cfg;
    SceneCfg omni_cfg;
    string sub_corrs_topic;
    string sub_trans_topic;
    string sub_uav_spc_topic;
    string sub_omni_spc_topic;
    string pub_global_T_topic;
    float singleloop_th_ratio;
    float single_loop_first_score_th;
    float single_loop_second_score_th;
    float cross_loop_first_score_th;
    float cross_loop_second_score_th;
    float score_voxel_size;
    float pf_resolution;
    float check_angel_esp;
    float check_t_esp;
    int check_cross_begin_num;
    string MergeMap_save_dir;
};
struct OptimizerCfg{
    double PriorNoiseScore;
    double LoopNoiseScore;
    double OdomNoiseScore;
    double Huber_delta;
    int relinearizeSkip;
    double relinearizeThreshold;
    string pose_save_dir;
};

#endif
