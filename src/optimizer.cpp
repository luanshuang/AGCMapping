#include <optimizer.h>

optimizer::optimizer(OptimizerCfg& optimizer_cfg)
{
    gtsam::ISAM2Params params;
    params.relinearizeThreshold = optimizer_cfg.relinearizeThreshold;
    params.relinearizeSkip = optimizer_cfg.relinearizeSkip;
    isam2_ = std::make_shared<gtsam::ISAM2>(params);
    PriorNoiseScore = std::pow(10, optimizer_cfg.PriorNoiseScore);
    LoopNoiseScore = std::pow(10, optimizer_cfg.LoopNoiseScore);
    OdomNoiseScore = std::pow(10, optimizer_cfg.OdomNoiseScore);
    WeakPriorNoiseScore = 1e5;
    Huber_delta = optimizer_cfg.Huber_delta;
    pose_save_dir = optimizer_cfg.pose_save_dir;
    update_initialEstimate_uav = false;
    global_T = Eigen::Matrix4f::Identity();

    IsotropicOdomNoise_ = gtsam::noiseModel::Isotropic::Sigma(6, OdomNoiseScore);
    IsotropicLoopNoise_ = gtsam::noiseModel::Isotropic::Sigma(6, LoopNoiseScore);

    gtsam::Vector PriorNoiseVector(6);
    PriorNoiseVector << PriorNoiseScore, PriorNoiseScore, PriorNoiseScore, PriorNoiseScore, PriorNoiseScore, PriorNoiseScore;
    PriorNoise_ = gtsam::noiseModel::Diagonal::Sigmas(PriorNoiseVector);

    gtsam::Vector OdomNoiseVector(6);
    OdomNoiseVector << OdomNoiseScore, OdomNoiseScore, OdomNoiseScore, OdomNoiseScore, OdomNoiseScore, OdomNoiseScore;
    OdomNoise_ = gtsam::noiseModel::Diagonal::Sigmas(OdomNoiseVector);

    gtsam::Vector LoopNoiseVector(6);
    LoopNoiseVector << LoopNoiseScore, LoopNoiseScore, LoopNoiseScore, LoopNoiseScore, LoopNoiseScore, LoopNoiseScore;
    RobustLoopNoise_ = gtsam::noiseModel::Robust::Create(gtsam::noiseModel::mEstimator::Huber::Create(Huber_delta),
                                                         gtsam::noiseModel::Diagonal::Sigmas(LoopNoiseVector));
    gtsam::Vector WeakPriorNoiseVector(6);
    WeakPriorNoiseVector << WeakPriorNoiseScore, WeakPriorNoiseScore, WeakPriorNoiseScore, WeakPriorNoiseScore, WeakPriorNoiseScore, WeakPriorNoiseScore;
    WeakPriorNoise_ = gtsam::noiseModel::Robust::Create(gtsam::noiseModel::mEstimator::Cauchy::Create(1.0),
                                                         gtsam::noiseModel::Diagonal::Variances(WeakPriorNoiseVector));
}

optimizer::~optimizer(){

}
gtsam::Pose3 optimizer::toGtsamPose(const Pose3F &pose){
    return gtsam::Pose3(gtsam::Rot3::RzRyRx(0.0, 0.0, 0.0), gtsam::Point3(pose.x, pose.y, pose.z));
}
gtsam::Pose3 optimizer::toGtsamPose(const Pose6F &pose){
    return gtsam::Pose3(gtsam::Rot3::RzRyRx(pose.yaw, pose.pitch, pose.roll), gtsam::Point3(pose.x, pose.y, pose.z));
}
gtsam::Pose3 optimizer::toGtsamPose(const Eigen::Matrix4f &matrix){
    gtsam::Rot3 rotation(matrix.block<3, 3>(0, 0).cast<double>());
    Eigen::Vector3d translation = matrix.block<3, 1>(0, 3).cast<double>();
    gtsam::Point3 translationPoint(translation(0), translation(1), translation(2));
    return gtsam::Pose3(rotation, translationPoint);
}
// void optimizer::add_odom_factor(int geneous, int idx_from, int idx_to, const Eigen::Matrix4f &pose_from, const Eigen::Matrix4f &pose_to){
//     gtsam::Key key_node_to = gtsam::Symbol(static_cast<char>('A' + geneous), idx_to);
//     gtsam::Pose3 Pose3_to = toGtsamPose(pose_to);
//     {
//         std::lock_guard<std::mutex> lock(initialEstimate_mtx);
//         initialEstimate.insert(key_node_to, Pose3_to);
//     }

//     if(geneous == 1 && idx_to < 1){
//         std::lock_guard<std::mutex> lock(gtsam_graph_mtx);
//         gtsam_graph.add(gtsam::PriorFactor<gtsam::Pose3>(key_node_to, Pose3_to, PriorNoise_));
//         std::cout << "add prior factor for " << geneous << " scene: " << idx_to;
//         outFile_log << "add prior factor for " << geneous << " scene: " << idx_to;
//     }else if(idx_to == 0){
//         std::lock_guard<std::mutex> lock(gtsam_graph_mtx);
//         gtsam_graph.add(gtsam::PriorFactor<gtsam::Pose3>(key_node_to, Pose3_to, WeakPriorNoise_));
//         std::cout << "add weak prior factor for " << geneous << " scene: " << idx_to;
//         outFile_log << "add weak prior factor for " << geneous << " scene: " << idx_to;
//     }else if (idx_to > 0){
//         std::lock_guard<std::mutex> lock(gtsam_graph_mtx);
//         gtsam::Key key_node_from = gtsam::Symbol(static_cast<char>('A' + geneous), idx_from);
//         gtsam::Pose3 Pose3_from = toGtsamPose(pose_from);
//         gtsam_graph.add(gtsam::BetweenFactor<gtsam::Pose3>(
//                 key_node_from, key_node_to, Pose3_from.between(Pose3_to), OdomNoise_
//             ));
//         std::cout << "add odom factor, geneous " << geneous << " : " << idx_from << " to " << idx_to << std::endl;
//         outFile_log << "add odom factor, geneous " << geneous << " : " << idx_from << " to " << idx_to << std::endl;
//     }
// }
void optimizer::add_odom_factor(int geneous, int idx_from, int idx_to, const Pose6F &pose_from, const Pose6F &pose_to, const Eigen::Matrix4f &scene2odom){
    
    gtsam::Key key_node_to = gtsam::Symbol(static_cast<char>('A' + geneous), idx_to);
    scene2odomMap[key_node_to] = scene2odom;
    gtsam::Pose3 Pose3_to = toGtsamPose(pose_to);
    keyTimestampMap[key_node_to] = pose_to.timestamp;

    if(geneous == 1 && idx_to == 0){
        std::lock_guard<std::mutex> lock(gtsam_graph_mtx);
        gtsam_graph.add(gtsam::PriorFactor<gtsam::Pose3>(key_node_to, Pose3_to, PriorNoise_));
        std::cout << "add prior factor for " << geneous << " scene: " << idx_to;
        outFile_log << "add prior factor for " << geneous << " scene: " << idx_to;
    }else if(idx_to == 0){
        std::lock_guard<std::mutex> lock(gtsam_graph_mtx);
        gtsam_graph.add(gtsam::PriorFactor<gtsam::Pose3>(key_node_to, Pose3_to, WeakPriorNoise_));
        std::cout << "add weak prior factor for " << geneous << " scene: " << idx_to;
        outFile_log << "add weak prior factor for " << geneous << " scene: " << idx_to;
    }else if (idx_to > 0){
        std::lock_guard<std::mutex> lock(gtsam_graph_mtx);
        gtsam::Key key_node_from = gtsam::Symbol(static_cast<char>('A' + geneous), idx_from);
        gtsam::Pose3 Pose3_from = toGtsamPose(pose_from);
        gtsam_graph.add(gtsam::BetweenFactor<gtsam::Pose3>(
                key_node_from, key_node_to, Pose3_from.between(Pose3_to), OdomNoise_
            ));
        // std::cout << "add odom factor, geneous " << geneous << " : " << idx_from << " to " << idx_to << std::endl;
        // outFile_log << "add odom factor, geneous " << geneous << " : " << idx_from << " to " << idx_to << std::endl;
    }
    {
        std::lock_guard<std::mutex> lock(initialEstimate_mtx);
        if(geneous == 1){
            initialEstimate.insert(key_node_to, Pose3_to);
        }else{
            initialEstimate.insert(key_node_to, toGtsamPose(global_T * pose3ToEigen(Pose3_to).cast<float>()));
        }
    }
}
void optimizer::add_loop_edge(int geneous_from, int scene_idx_from, int key_idx_from, int geneous_to, int scene_idx_to, int key_idx_to, const Eigen::Matrix4f &transform, const Eigen::Matrix4f& check_T){
    gtsam::Key key_node_from = gtsam::Symbol(static_cast<char>('A' + geneous_from), key_idx_from);
    gtsam::Key key_node_to = gtsam::Symbol(static_cast<char>('A' + geneous_to), key_idx_to);
    {
        std::lock_guard<std::mutex> lock1(gtsam_graph_mtx);
        std::lock_guard<std::mutex> lock2(initialEstimate_mtx);
        gtsam_graph.add(gtsam::BetweenFactor<gtsam::Pose3>(
                key_node_from, key_node_to, toGtsamPose(transform.inverse()), RobustLoopNoise_
            ));
        
        if(geneous_from == geneous_to){
            std::cout << "add single loop factor: " << geneous_from << " " << scene_idx_from << " to " << geneous_to << " " << scene_idx_to 
                        << "-------------------------------------------------" << std::endl;
            outFile_log << "add single loop factor: " << geneous_from << " " << scene_idx_from << " to " << geneous_to << " " << scene_idx_to 
                        << "-------------------------------------------------" << std::endl;
            loop_trans_log << static_cast<char>('A' + geneous_from) << " " << scene_idx_from << " "
                            << static_cast<char>('A' + geneous_to) << " " << scene_idx_to << std::endl;
            loop_trans_log << transform << std::endl;
        }else{
            std::cout << "add cross loop factor: " << geneous_from << " " << scene_idx_from << " to " << geneous_to << " " << scene_idx_to
                        << "+++++++++++++++++++++++++++++++++++++++++++++++++" << std::endl;
            outFile_log << "add cross loop factor: " << geneous_from << " " << scene_idx_from << " to " << geneous_to << " " << scene_idx_to
                        << "+++++++++++++++++++++++++++++++++++++++++++++++++" << std::endl;
            if(geneous_from == OMNI_GENEOUS){
                loop_trans_log << "A " << scene_idx_to << " B " << scene_idx_from << std::endl;
                loop_trans_log << transform.inverse() << std::endl;
            }else{
                loop_trans_log << "A " << scene_idx_from << " B " << scene_idx_to << std::endl;
                loop_trans_log << transform << std::endl;
            }
            global_T = check_T;
            if(!update_initialEstimate_uav){
                std::cout << "update initialEstimate_uav!" << std::endl;
                for (const auto& key_value : initialEstimate) {
                    gtsam::Key key = key_value.key;
                    if (gtsam::Symbol(key).chr() == 'A') {
                        gtsam::Pose3 pose_before = initialEstimate.at<gtsam::Pose3>(key);
                        gtsam::Pose3 pose_after = toGtsamPose(global_T * pose3ToEigen(pose_before).cast<float>());
                        initialEstimate.update(key, pose_after);
                    }
                }
                update_initialEstimate_uav = true;
            }
        }
    }
}
void optimizer::isamUpdate(int graphUpdateTimes){
    std::cout << "start isamUpdate! " << std::endl;
    outFile_log << "start isamUpdate! " << std::endl;
    {
        std::lock_guard<std::mutex> lock1(gtsam_graph_mtx);
        std::lock_guard<std::mutex> lock2(initialEstimate_mtx);
        try {
            // 尝试更新 ISAM2
            isam2_->update(gtsam_graph, initialEstimate);
        } catch (const std::exception& e) {
            // 捕获异常并打印错误信息
            std::cerr << "Exception caught during ISAM2 update: " << e.what() << std::endl;

            // 打印因子图中的因子
            std::cout << "Printing graph factors:" << std::endl;
            for (int i = 0; i < gtsam_graph.size(); ++i) {
                auto factor = gtsam_graph.at(i);
                if (factor) {
                    std::cout << "Factor " << i << ": Keys = [";
                    for (const auto& key : factor->keys()) {
                        gtsam::Symbol symbol(key); // 如果需要可读的符号表示
                        std::cout << symbol << " "; 
                    }
                    std::cout << "]" << std::endl;
                } else {
                    std::cout << "Factor " << i << ": nullptr" << std::endl;
                }
            }

            // 打印变量初始估计
            std::cout << "Printing initial estimates:" << std::endl;
            for (const auto& key_value : initialEstimate) {
                gtsam::Key key = key_value.key;
                gtsam::Pose3 pose = key_value.value.cast<gtsam::Pose3>(); // 确保转换为Pose3
                Eigen::Matrix4d pose4d = pose3ToEigen(pose);
                // 提取geneous和idx
                char geneous = gtsam::Symbol(key).chr(); // 获取字符部分，代表geneous
                int idx = gtsam::Symbol(key).index(); // 获取索引部分，代表idx
                std::cout << geneous << ' ' << idx << std::endl;
            }
            std::terminate();
        }
        gtsam_graph.resize(0);
        initialEstimate.clear();
    }
    for(int i=0; i < graphUpdateTimes; i++){
        isam2_->update();
    }
    isamCurrentEstimate = isam2_->calculateEstimate();
}
void optimizer::LM_Optimize(){

    std::lock_guard<std::mutex> lock1(gtsam_graph_mtx);
    std::lock_guard<std::mutex> lock2(initialEstimate_mtx);
    lmo_ = std::make_shared<LevenbergMarquardtOptimizer>(gtsam_graph, initialEstimate);
    isamCurrentEstimate = lmo_->optimize();
    std::cout << "LM_Optimize! " << std::endl;
    outFile_log << "LM_Optimize! " << std::endl;
}
Eigen::Matrix4d optimizer::pose3ToEigen(const gtsam::Pose3& pose) {
    Eigen::Matrix4d mat = Eigen::Matrix4d::Identity();
    Eigen::Matrix3d rotation = pose.rotation().matrix().cast<double>();
    Eigen::Vector3d translation(pose.translation().x(), 
                                pose.translation().y(), 
                                pose.translation().z());
    mat.block<3, 3>(0, 0) = rotation;
    mat.block<3, 1>(0, 3) = translation;
    return mat;
}
void optimizer::load_gtsam_poses(){
    std::time_t now = std::time(nullptr);
    std::tm* localTime = std::localtime(&now);
    std::ostringstream oss;
    oss << std::put_time(localTime, "%m-%d_%H-%M");
    // std::string pose_save_path = pose_save_dir + oss.str() + "-poses.txt";
    std::string pose_m4f_save_path = pose_save_dir + "poses.txt";
    std::string pose_tum0_save_path = pose_save_dir + "tum_g01.txt";
    std::string pose_tum1_save_path = pose_save_dir + "tum_g06.txt";
    std::string pose_kitti0_save_path = pose_save_dir + "kitti_0.txt";
    std::string pose_kitti1_save_path = pose_save_dir + "kitti_1.txt";

    std::ofstream outFile_m4f(pose_m4f_save_path);
    std::ofstream outFile_tum0(pose_tum0_save_path);
    std::ofstream outFile_tum1(pose_tum1_save_path);
    std::ofstream outFile_kitti0(pose_kitti0_save_path);
    std::ofstream outFile_kitti1(pose_kitti1_save_path);
    for (const auto& keyValue : global_optimizer_->isamCurrentEstimate) {
        gtsam::Key key = keyValue.key;
        gtsam::Pose3 pose = keyValue.value.cast<gtsam::Pose3>(); // 确保转换为Pose3
        Eigen::Matrix4d pose4d = pose3ToEigen(pose);
        // 提取geneous和idx
        char geneous = gtsam::Symbol(key).chr(); // 获取字符部分，代表geneous
        int idx = gtsam::Symbol(key).index(); // 获取索引部分，代表idx

        outFile_m4f << geneous << " " << idx << std::endl;
        outFile_m4f << pose4d << std::endl;

        Eigen::Matrix4d odom_pose = pose4d;
        Eigen::Vector3d translation = odom_pose.block<3, 1>(0, 3);
        Eigen::Matrix3d rotation = odom_pose.block<3, 3>(0, 0);
        Eigen::Quaterniond quaternion(rotation);
        
        // 输出TUM格式： timestamp x y z qx qy qz qw
        if(geneous == 'A'){
            outFile_tum0 << std::fixed << std::setprecision(3);
            outFile_tum0 << keyTimestampMap[key] << " "
                    << std::fixed << std::setprecision(4)
                    << translation.x() << " "
                    << translation.y() << " "
                    << translation.z() << " "
                    << quaternion.x() << " "
                    << quaternion.y() << " "
                    << quaternion.z() << " "
                    << quaternion.w() << std::endl;
            for (int i = 0; i < odom_pose.rows()-1; ++i) {
                for (int j = 0; j < odom_pose.cols(); ++j) {
                    outFile_kitti0 << odom_pose(i, j); 
                    if(i != 2 || j != 3)
                        outFile_kitti0 << " ";
                }
            }
            outFile_kitti0 << std::endl;
        }else if(geneous == 'B'){
            outFile_tum1 << std::fixed << std::setprecision(3);
            outFile_tum1 << keyTimestampMap[key] << " "
                    << std::fixed << std::setprecision(4)
                    << translation.x() << " "
                    << translation.y() << " "
                    << translation.z() << " "
                    << quaternion.x() << " "
                    << quaternion.y() << " "
                    << quaternion.z() << " "
                    << quaternion.w() << std::endl;
            for (int i = 0; i < odom_pose.rows()-1; ++i) {
                for (int j = 0; j < odom_pose.cols(); ++j) {
                    outFile_kitti1 << odom_pose(i, j); 
                    if(i != 2 || j != 3)
                        outFile_kitti1 << " ";
                }
            }
            outFile_kitti1 << std::endl;

        }
    }
    outFile_m4f.close();
    outFile_tum0.close();
    outFile_tum1.close();
    outFile_kitti0.close();
    outFile_kitti1.close();
}
std::shared_ptr<optimizer> global_optimizer_;