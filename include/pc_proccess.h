#ifndef PC_PROCCESS_H
#define PC_PROCCESS_H
#include <ros/ros.h>
#include <sensor_msgs/PointCloud2.h>
#include <nav_msgs/Odometry.h>
#include <message_filters/subscriber.h>
#include <message_filters/sync_policies/approximate_time.h>
#include <message_filters/synchronizer.h>
#include <pcl/filters/voxel_grid.h>
#include <pcl/filters/passthrough.h>
#include <pcl_conversions/pcl_conversions.h>
#include <pcl/registration/gicp.h>
#include <cassert>
#include <omp.h>
#include <queue>
#include <memory>
#include <string>
#include <utility.h>

typedef message_filters::sync_policies::ApproximateTime<sensor_msgs::PointCloud2, nav_msgs::Odometry> PC_ODOM;
typedef std::string string;
class pc_proccess{
private:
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
    int frame_id;
    bool data_save_en;
    string data_save_dir;

    nav_msgs::Odometry current_odom;
    Eigen::Matrix4f delta_T;
    Eigen::Matrix4f currkeypose_scene2odom;
    pcl::VoxelGrid<PointType> downSizeFilter;
    pcl::VoxelGrid<PointType> downSizeFilter_dense;
    std::vector<PointCloud> point_cloud_queue; // 点云队列
    std::vector<nav_msgs::Odometry> pose_queue; // 位姿队列
    PointCloud curr_keyframe;
    Pose6F last_keypose;
    Pose6F curr_keypose;
    Scene last_scene;
    Scene curr_scene;
    ros::Publisher cloud_scene_pub;
    ros::Publisher odom_after_loop_pub;
    std::vector<Scene> scene_vector;
    std::vector<Pose6F> keypose_vector;
    std::vector<PointCloud> keyframe_vector;

    message_filters::Subscriber<sensor_msgs::PointCloud2> cloud_sub;
    message_filters::Subscriber<nav_msgs::Odometry> odom_sub;
    message_filters::Synchronizer<PC_ODOM> sync_PC_ODOM;
    pcl::GeneralizedIterativeClosestPoint<PointType, PointType> gicp;

protected:

public:
    pc_proccess(ros::NodeHandle& nh, SceneCfg& scene_cfg);
    ~pc_proccess();
    Eigen::Matrix4f pose6f_to_matrix(const Pose6F& pose);
    void PublishPointCloud();
    // void PublishOdomAfterLoop();
    void Directfilter(PointCloud::Ptr origin, double height);
    void save_scene();
    void save_keyframe();
    void gridFilter(PointCloud::Ptr origin, double resolution, int threshold);
    void CylinderFilter(PointCloud::Ptr origin, double height);
    void norm_pc(PointCloud::Ptr accumulated_cloud);
    void norm_key_pc();
    bool Sample_flag();
    // Eigen::Vector3f Quaternion2Euler(Eigen::Quaternionf& q);
    void update_curr_scene_pose();
    void AddNewScene();
    void PC_ODOM_callback(const sensor_msgs::PointCloud2ConstPtr& cloud_msg,
                        const nav_msgs::OdometryConstPtr& odom_msg);
    std::vector<Scene> get_scene_vector();
    Eigen::Matrix4f get_scene_pose(int scene_idx);
    // Eigen::Matrix4f get_scene_to_odom(int scene_idx);
    void set_sparse_pc_(int scene_idx, const CloudPtr& pc_);
    int get_scene_vector_size();
    int get_keyframe_idx(int scene_idx);
    CloudPtr get_sparse_pc_(int scene_idx);
    CloudPtr get_scene_pc_(int scene_idx);
    CloudPtr get_dense_pc_(int scene_idx);
    // Eigen::Matrix4f get_scene_pose4f(int scene_idx);
    void change_T(const Eigen::Matrix4f& matrix);
};
#endif