#ifndef MATCH_H
#define MATCH_H
#include <vector>
#include <unordered_set>
#include <cmath>
#include <map>
#include <Eigen/Dense>
#include <gtsam/geometry/Pose3.h>
#include <pcl/registration/gicp.h>
#include <pc_proccess.h>
typedef std::string string;
struct CrossData {
    int src_geneous;
    int src_scene_idx;
    int ref_geneous;
    int ref_scene_idx;
    Eigen::Matrix4f tran;
    Eigen::Matrix4f check_T;

    CrossData(int src_geneous, int src_scene_idx, int ref_geneous, int ref_scene_idx, 
                const Eigen::Matrix4f& tran, const Eigen::Matrix4f& check_T)
        : src_geneous(src_geneous), src_scene_idx(src_scene_idx), ref_geneous(ref_geneous), ref_scene_idx(ref_scene_idx), 
                tran(tran), check_T(check_T) {}
};

class match
{
private:
    std::shared_ptr<pc_proccess> pc_processor_uav_;
    std::shared_ptr<pc_proccess> pc_processor_omni_;
    ros::Subscriber corrs_sub;
    ros::Subscriber trans_sub;
    ros::Subscriber spc_sub_uav;
    ros::Subscriber spc_sub_omni;
    ros::Publisher global_T_pub;
    pcl::GeneralizedIterativeClosestPoint<PointType, PointType> gicp;
    pcl::VoxelGrid<PointType> score_voxel_filter;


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

    int omni_loop_num;
    int uav_loop_num;
    int cross_loop_num;
    bool check_cross_init;
    std::vector<CrossData> cross_datas;
    std::vector<Eigen::Vector3f> check_ts;
    Eigen::Matrix3f avg_check_R;
    Eigen::Vector3f avg_check_t;
    int check_t_nums;
    
public:
    match(ros::NodeHandle &nh, MatchCfg& match_cfg);
    ~match();
    void Publish_global_T(const Eigen::Matrix4f& transformation_matrix);
    void CorrsMatrix2EigenMatrix(Eigen::MatrixXf& matches, const std::shared_ptr<pcl::PointCloud<Corr>>& corrs_matrix_);
    void Tran2EigenMatrix(Eigen::Matrix4f& ransac_result, const std::shared_ptr<pcl::PointCloud<Tran>>& tran);
    void corrs_matrix_callback(const sensor_msgs::PointCloud2::ConstPtr& corrs_matrix_msg);
    void trans_callback(const sensor_msgs::PointCloud2::ConstPtr& tran_msg);
    void sparse_pc_callback_uav(const sensor_msgs::PointCloud2::ConstPtr& sparse_pc_msg);
    void sparse_pc_callback_omni(const sensor_msgs::PointCloud2::ConstPtr& sparse_pc_msg);
    float score(const CloudPtr& src_pc_, const CloudPtr& ref_pc_, const Eigen::Matrix4f& transformation);
    Eigen::Matrix4f pose3ToEigen(const gtsam::Pose3& pose);
    Eigen::Matrix4f run_tcf(const Eigen::MatrixXf& matches);
    Eigen::Matrix4f run_gicp(const CloudPtr& src_pc_, const CloudPtr& ref_pc_, Eigen::Matrix4f& initial_transformation, float& gicp_fitness);
    // void update_all_poses();
    bool check_similar_T(const Eigen::Matrix4f& T1, const Eigen::Matrix4f& T2, float angel_esp, float t_esp);
    bool check_single_loop(int geneous, int src_scene_idx, int ref_scene_idx, const Eigen::Matrix4f& final_transformation, Eigen::Matrix4f& check_tran);
    void build_check_ts();
    bool check_cross_loop(int src_geneous, int src_scene_idx, int ref_geneous, int ref_scene_idx, const Eigen::Matrix4f& final_transformation, Eigen::Matrix4f& check_tran);
    void save_pcd();
};
extern std::shared_ptr<match> matcher_;

#endif