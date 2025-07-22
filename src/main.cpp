#include <yaml-cpp/yaml.h>
#include <utility.h>
#include <match.h>
#include <optimizer.h>
#include <csignal>
std::ofstream outFile_log;
std::ofstream loop_trans_log;
std::ofstream frame_id_log;
void load_params(ros::NodeHandle& nh){
    SceneCfg uav_cfg;
    SceneCfg omni_cfg;
    MatchCfg match_cfg;
    OptimizerCfg optimizer_cfg;
    bool log_en;
    string log_save_dir;
    string loop_trans_path;

    nh.param<string>("UavSceneCfg/sub_lidar_topic",uav_cfg.sub_lidar_topic,"/cloud_registered_uav");
    nh.param<string>("UavSceneCfg/sub_odom_topic",uav_cfg.sub_odom_topic,"/Odometry_uav");
    nh.param<string>("UavSceneCfg/pub_scene_topic",uav_cfg.pub_scene_topic,"/cloud_scene_uav");
    nh.param<string>("UavSceneCfg/pub_odom_topic",uav_cfg.pub_odom_topic,"/odom_after_loop_uav");
    nh.param<int>("UavSceneCfg/queue_length",uav_cfg.queue_length,120);
    nh.param<int>("UavSceneCfg/geneous",uav_cfg.geneous,0);
    nh.param<double>("UavSceneCfg/radius",uav_cfg.radius,35.0);
    nh.param<float>("UavSceneCfg/init_z",uav_cfg.init_z,16.5);
    nh.param<float>("UavSceneCfg/DownSampleSize_xy",uav_cfg.DownSampleSize_xy,0.4);
    nh.param<float>("UavSceneCfg/DownSampleSize_z",uav_cfg.DownSampleSize_z,0.2);
    nh.param<float>("UavSceneCfg/blind",uav_cfg.blind,5.0);
    nh.param<bool>("UavSceneCfg/ground_remove",uav_cfg.ground_remove,true);
    nh.param<int>("UavSceneCfg/groud_remove_th",uav_cfg.groud_remove_th,4);
    nh.param<float>("UavSceneCfg/groud_remove_resolution",uav_cfg.groud_remove_resolution,0.2);
    nh.param<float>("UavSceneCfg/sample_dis",uav_cfg.sample_dis,10.0);
    nh.param<bool>("UavSceneCfg/Scene_circle",uav_cfg.Scene_circle,true);
    nh.param<bool>("UavSceneCfg/data_save_en",uav_cfg.data_save_en,true);
    nh.param<string>("UavSceneCfg/data_save_dir",uav_cfg.data_save_dir,"/home/ls/laji/");

    nh.param<string>("OmniSceneCfg/sub_lidar_topic",omni_cfg.sub_lidar_topic,"/cloud_registered_omni");
    nh.param<string>("OmniSceneCfg/sub_odom_topic",omni_cfg.sub_odom_topic,"/Odometry_omni");
    nh.param<string>("OmniSceneCfg/pub_scene_topic",omni_cfg.pub_scene_topic,"/cloud_scene_omni");
    nh.param<string>("OmniSceneCfg/pub_odom_topic",omni_cfg.pub_odom_topic,"/odom_after_loop_omni");
    nh.param<int>("OmniSceneCfg/queue_length",omni_cfg.queue_length,120);
    nh.param<int>("OmniSceneCfg/geneous",omni_cfg.geneous,1);
    nh.param<double>("OmniSceneCfg/radius",omni_cfg.radius,35.0);
    nh.param<float>("OmniSceneCfg/init_z",omni_cfg.init_z,0.0);
    nh.param<float>("OmniSceneCfg/DownSampleSize_xy",omni_cfg.DownSampleSize_xy,0.4);
    nh.param<float>("OmniSceneCfg/DownSampleSize_z",omni_cfg.DownSampleSize_z,0.2);
    nh.param<float>("OmniSceneCfg/blind",omni_cfg.blind,5.0);
    nh.param<bool>("OmniSceneCfg/ground_remove",omni_cfg.ground_remove,true);
    nh.param<int>("OmniSceneCfg/groud_remove_th",omni_cfg.groud_remove_th,2);
    nh.param<float>("OmniSceneCfg/groud_remove_resolution",omni_cfg.groud_remove_resolution,0.2);
    nh.param<float>("OmniSceneCfg/sample_dis",omni_cfg.sample_dis,10.0);
    nh.param<bool>("OmniSceneCfg/Scene_circle",omni_cfg.Scene_circle,true);
    nh.param<bool>("OmniSceneCfg/data_save_en",omni_cfg.data_save_en,true);
    nh.param<string>("OmniSceneCfg/data_save_dir",omni_cfg.data_save_dir,"/home/ls/laji/");

    nh.param<string>("MatchCfg/sub_corrs_topic",match_cfg.sub_corrs_topic,"/corrs_matrix");
    nh.param<string>("MatchCfg/sub_trans_topic",match_cfg.sub_trans_topic,"/ransac_results");
    nh.param<string>("MatchCfg/sub_uav_spc_topic",match_cfg.sub_uav_spc_topic,"/sparse_pc_uav");
    nh.param<string>("MatchCfg/sub_omni_spc_topic",match_cfg.sub_omni_spc_topic,"/sparse_pc_omni");
    nh.param<string>("MatchCfg/pub_global_T_topic",match_cfg.pub_global_T_topic,"/global_transformation");
    nh.param<float>("MatchCfg/singleloop_th_ratio",match_cfg.singleloop_th_ratio,0.3);
    nh.param<float>("MatchCfg/single_loop_first_score_th",match_cfg.single_loop_first_score_th,0.3);
    nh.param<float>("MatchCfg/single_loop_second_score_th",match_cfg.single_loop_second_score_th,0.4);
    nh.param<float>("MatchCfg/cross_loop_first_score_th",match_cfg.cross_loop_first_score_th,0.2);
    nh.param<float>("MatchCfg/cross_loop_second_score_th",match_cfg.cross_loop_second_score_th,0.3);
    nh.param<float>("MatchCfg/score_voxel_size",match_cfg.score_voxel_size,1.0);
    nh.param<float>("MatchCfg/pf_resolution",match_cfg.pf_resolution,0.5);
    nh.param<float>("MatchCfg/check_angel_esp",match_cfg.check_angel_esp,10.0);
    nh.param<float>("MatchCfg/check_t_esp",match_cfg.check_t_esp,10.0);
    nh.param<int>("MatchCfg/check_cross_begin_num",match_cfg.check_cross_begin_num,5);
    nh.param<string>("MatchCfg/MergeMap_save_dir",match_cfg.MergeMap_save_dir,"/home/ls/GA-SLAM_copy/");

    nh.param<double>("OptimizerCfg/PriorNoiseScore",optimizer_cfg.PriorNoiseScore,1e-12);
    nh.param<double>("OptimizerCfg/LoopNoiseScore",optimizer_cfg.LoopNoiseScore,1e-6);
    nh.param<double>("OptimizerCfg/OdomNoiseScore",optimizer_cfg.OdomNoiseScore,1e-5);
    nh.param<double>("OptimizerCfg/OdomNoiseScore",optimizer_cfg.relinearizeThreshold,0.01);
    nh.param<double>("OptimizerCfg/Huber_delta",optimizer_cfg.Huber_delta,10.0);
    nh.param<int>("OptimizerCfg/OdomNoiseScore",optimizer_cfg.relinearizeSkip,1);
    nh.param<string>("OptimizerCfg/pose_save_dir",optimizer_cfg.pose_save_dir,"/home/ls/GA-SLAM_copy/");

    nh.param<bool>("Log/log_en",log_en,true);
    nh.param<string>("Log/log_save_dir",log_save_dir,"/home/ls/GA-SLAM_copy/");
    nh.param<string>("Log/loop_trans_path",loop_trans_path,"/home/ls/GA-SLAM_copy/loop_trans.txt");

    match_cfg.uav_cfg = uav_cfg;
    match_cfg.omni_cfg = omni_cfg;
    matcher_ = std::make_shared<match>(nh, match_cfg);
    global_optimizer_ = std::make_shared<optimizer>(optimizer_cfg);

    if(log_en){
        std::time_t now = std::time(nullptr);
        std::tm* localTime = std::localtime(&now);
        std::ostringstream oss;
        oss << std::put_time(localTime, "%m-%d_%H-%M");
        std::string logfile_path = log_save_dir + oss.str() + "-log.txt";
        loop_trans_log.open(loop_trans_path);
        outFile_log.open(logfile_path);
        frame_id_log.open(optimizer_cfg.pose_save_dir + "frame_id.txt");

        outFile_log << "UavSceneCfg:" << std::endl;
        outFile_log << "  sub_lidar_topic: " << uav_cfg.sub_lidar_topic << std::endl;
        outFile_log << "  sub_odom_topic: " << uav_cfg.sub_odom_topic << std::endl;
        outFile_log << "  queue_length: " << uav_cfg.queue_length << std::endl;
        outFile_log << "  geneous: " << uav_cfg.geneous << std::endl;
        outFile_log << "  radius: " << uav_cfg.radius << std::endl;
        outFile_log << "  init_z: " << uav_cfg.init_z << std::endl;
        outFile_log << "  DownSampleSize_xy: " << uav_cfg.DownSampleSize_xy << std::endl;
        outFile_log << "  DownSampleSize_z: " << uav_cfg.DownSampleSize_z << std::endl;
        outFile_log << "  blind: " << uav_cfg.blind << std::endl;
        outFile_log << "  ground_remove: " << uav_cfg.ground_remove << std::endl;
        outFile_log << "  groud_remove_th: " << uav_cfg.groud_remove_th << std::endl;
        outFile_log << "  groud_remove_resolution: " << uav_cfg.groud_remove_resolution << std::endl;
        outFile_log << "  sample_dis: " << uav_cfg.sample_dis << std::endl;
        outFile_log << "  Scene_circle: " << uav_cfg.Scene_circle << std::endl;
        outFile_log << "  data_save_dir: " << uav_cfg.data_save_dir << std::endl;

        outFile_log << "OmniSceneCfg:" << std::endl;
        outFile_log << "  sub_lidar_topic: " << omni_cfg.sub_lidar_topic << std::endl;
        outFile_log << "  sub_odom_topic: " << omni_cfg.sub_odom_topic << std::endl;
        outFile_log << "  queue_length: " << omni_cfg.queue_length << std::endl;
        outFile_log << "  geneous: " << omni_cfg.geneous << std::endl;
        outFile_log << "  radius: " << omni_cfg.radius << std::endl;
        outFile_log << "  init_z: " << omni_cfg.init_z << std::endl;
        outFile_log << "  DownSampleSize_xy: " << omni_cfg.DownSampleSize_xy << std::endl;
        outFile_log << "  DownSampleSize_z: " << omni_cfg.DownSampleSize_z << std::endl;
        outFile_log << "  ground_remove: " << omni_cfg.ground_remove << std::endl;
        outFile_log << "  groud_remove_th: " << omni_cfg.groud_remove_th << std::endl;
        outFile_log << "  groud_remove_resolution: " << omni_cfg.groud_remove_resolution << std::endl;
        outFile_log << "  sample_dis: " << omni_cfg.sample_dis << std::endl;
        outFile_log << "  Scene_circle: " << omni_cfg.Scene_circle << std::endl;
        outFile_log << "  data_save_dir: " << omni_cfg.data_save_dir << std::endl;

        outFile_log << "MatchCfg:" << std::endl;
        outFile_log << "  sub_corrs_topic: " << match_cfg.sub_corrs_topic << std::endl;
        outFile_log << "  single_loop_first_score_th: " << match_cfg.single_loop_first_score_th << std::endl;
        outFile_log << "  single_loop_second_score_th: " << match_cfg.single_loop_second_score_th << std::endl;
        outFile_log << "  cross_loop_first_score_th: " << match_cfg.cross_loop_first_score_th << std::endl;
        outFile_log << "  cross_loop_second_score_th: " << match_cfg.cross_loop_second_score_th << std::endl;
        outFile_log << "  pf_resolution: " << match_cfg.pf_resolution << std::endl;
        outFile_log << "  check_angel_esp: " << match_cfg.check_angel_esp << std::endl;
        outFile_log << "  check_t_esp: " << match_cfg.check_t_esp << std::endl;
        outFile_log << "  MergeMap_save_dir: " << match_cfg.MergeMap_save_dir << std::endl;

        outFile_log << "OptimizerCfg:" << std::endl;
        outFile_log << "  PriorNoiseScore: " << optimizer_cfg.PriorNoiseScore << std::endl;
        outFile_log << "  LoopNoiseScore: " << optimizer_cfg.LoopNoiseScore << std::endl;
        outFile_log << "  OdomNoiseScore: " << optimizer_cfg.OdomNoiseScore << std::endl;
        outFile_log << "  pose_save_dir: " << optimizer_cfg.pose_save_dir << std::endl;
    }

    std::cout << "UavSceneCfg:" << std::endl;
    std::cout << "  sub_lidar_topic: " << uav_cfg.sub_lidar_topic << std::endl;
    std::cout << "  sub_odom_topic: " << uav_cfg.sub_odom_topic << std::endl;
    std::cout << "  queue_length: " << uav_cfg.queue_length << std::endl;
    std::cout << "  geneous: " << uav_cfg.geneous << std::endl;
    std::cout << "  radius: " << uav_cfg.radius << std::endl;
    std::cout << "  init_z: " << uav_cfg.init_z << std::endl;
    std::cout << "  DownSampleSize_xy: " << uav_cfg.DownSampleSize_xy << std::endl;
    std::cout << "  DownSampleSize_z: " << uav_cfg.DownSampleSize_z << std::endl;
    std::cout << "  blind: " << uav_cfg.blind << std::endl;
    std::cout << "  ground_remove: " << uav_cfg.ground_remove << std::endl;
    std::cout << "  groud_remove_th: " << uav_cfg.groud_remove_th << std::endl;
    std::cout << "  groud_remove_resolution: " << uav_cfg.groud_remove_resolution << std::endl;
    std::cout << "  sample_dis: " << uav_cfg.sample_dis << std::endl;
    std::cout << "  Scene_circle: " << uav_cfg.Scene_circle << std::endl;
    std::cout << "  data_save_dir: " << uav_cfg.data_save_dir << std::endl;

    std::cout << "OmniSceneCfg:" << std::endl;
    std::cout << "  sub_lidar_topic: " << omni_cfg.sub_lidar_topic << std::endl;
    std::cout << "  sub_odom_topic: " << omni_cfg.sub_odom_topic << std::endl;
    std::cout << "  queue_length: " << omni_cfg.queue_length << std::endl;
    std::cout << "  geneous: " << omni_cfg.geneous << std::endl;
    std::cout << "  radius: " << omni_cfg.radius << std::endl;
    std::cout << "  init_z: " << omni_cfg.init_z << std::endl;
    std::cout << "  DownSampleSize_xy: " << omni_cfg.DownSampleSize_xy << std::endl;
    std::cout << "  DownSampleSize_z: " << omni_cfg.DownSampleSize_z << std::endl;
    std::cout << "  ground_remove: " << omni_cfg.ground_remove << std::endl;
    std::cout << "  groud_remove_th: " << omni_cfg.groud_remove_th << std::endl;
    std::cout << "  groud_remove_resolution: " << omni_cfg.groud_remove_resolution << std::endl;
    std::cout << "  sample_dis: " << omni_cfg.sample_dis << std::endl;
    std::cout << "  Scene_circle: " << omni_cfg.Scene_circle << std::endl;
    std::cout << "  data_save_dir: " << omni_cfg.data_save_dir << std::endl;

    std::cout << "MatchCfg:" << std::endl;
    std::cout << "  sub_corrs_topic: " << match_cfg.sub_corrs_topic << std::endl;
    std::cout << "  single_loop_first_score_th: " << match_cfg.single_loop_first_score_th << std::endl;
    std::cout << "  single_loop_second_score_th: " << match_cfg.single_loop_second_score_th << std::endl;
    std::cout << "  cross_loop_first_score_th: " << match_cfg.cross_loop_first_score_th << std::endl;
    std::cout << "  cross_loop_second_score_th: " << match_cfg.cross_loop_second_score_th << std::endl;
    std::cout << "  pf_resolution: " << match_cfg.pf_resolution << std::endl;
    std::cout << "  check_angel_esp: " << match_cfg.check_angel_esp << std::endl;
    std::cout << "  check_t_esp: " << match_cfg.check_t_esp << std::endl;
    std::cout << "  MergeMap_save_dir: " << match_cfg.MergeMap_save_dir << std::endl;

    std::cout << "OptimizerCfg:" << std::endl;
    std::cout << "  PriorNoiseScore: " << optimizer_cfg.PriorNoiseScore << std::endl;
    std::cout << "  LoopNoiseScore: " << optimizer_cfg.LoopNoiseScore << std::endl;
    std::cout << "  OdomNoiseScore: " << optimizer_cfg.OdomNoiseScore << std::endl;
    std::cout << "  pose_save_dir: " << optimizer_cfg.pose_save_dir << std::endl;

    std::cout << "Log:" << std::endl;
    std::cout << "  log_en: " << log_en << std::endl;
    std::cout << "  log_save_dir: " << log_save_dir << std::endl;
    std::cout << "  loop_trans_path: " << loop_trans_path << std::endl;
}
void signalHandler(int signum) {
    std::cout << "Interrupt signal (" << signum << ") received." << std::endl;
    global_optimizer_->LM_Optimize();
    global_optimizer_->load_gtsam_poses();
    // matcher_->save_pcd();
    outFile_log.close();
    loop_trans_log.close();
    frame_id_log.close();
    ros::shutdown();
    exit(signum);  // 终止程序
}
int main(int argc, char** argv) {
    ros::init(argc, argv, "ga_slam");
    ros::NodeHandle nh;
    load_params(nh);

    signal(SIGINT, signalHandler);
    // 启动 AsyncSpinner 来处理回调
    ros::AsyncSpinner spinner(3);  // 设置线程数，例如4
    spinner.start();
    // 等待节点关闭
    ros::waitForShutdown();
    
    // global_optimizer_->isamUpdate(50);
    // global_optimizer_->load_gtsam_poses();
    // matcher_->save_pcd();
    // outFile_log.close();
    return 0;
}

