#include <match.h>
#include <optimizer.h>
#include <tcf.h>

using namespace std;
std::shared_ptr<match> matcher_;
match::match(ros::NodeHandle &nh, MatchCfg& match_cfg){
    pc_processor_uav_ = std::make_shared<pc_proccess>(nh, match_cfg.uav_cfg);
    pc_processor_omni_ = std::make_shared<pc_proccess>(nh, match_cfg.omni_cfg);
    corrs_sub = nh.subscribe(match_cfg.sub_corrs_topic, 20, &match::corrs_matrix_callback, this);
    trans_sub = nh.subscribe(match_cfg.sub_trans_topic, 20, &match::trans_callback, this);
    spc_sub_uav = nh.subscribe(match_cfg.sub_uav_spc_topic, 10, &match::sparse_pc_callback_uav, this);
    spc_sub_omni = nh.subscribe(match_cfg.sub_omni_spc_topic, 10, &match::sparse_pc_callback_omni, this);
    global_T_pub = nh.advertise<sensor_msgs::PointCloud2>(match_cfg.pub_global_T_topic, 10);

    gicp.setMaximumOptimizerIterations(100); // 设置最大迭代次数
    gicp.setTransformationEpsilon(1e-6);    // 设置变换收敛阈值
    gicp.setMaxCorrespondenceDistance(0.3);

    singleloop_th_ratio = match_cfg.singleloop_th_ratio;
    single_loop_first_score_th = match_cfg.single_loop_first_score_th;
    single_loop_second_score_th = match_cfg.single_loop_second_score_th;
    cross_loop_first_score_th = match_cfg.cross_loop_first_score_th;
    cross_loop_second_score_th = match_cfg.cross_loop_second_score_th;
    score_voxel_size = match_cfg.score_voxel_size;
    pf_resolution = match_cfg.pf_resolution;
    omni_loop_num = 0;
    uav_loop_num = 0;
    cross_loop_num = 0;
    avg_check_R = Eigen::Matrix3f::Identity();
    avg_check_t = Eigen::Vector3f::Zero();
    check_angel_esp = match_cfg.check_angel_esp;
    check_t_esp = match_cfg.check_t_esp;
    check_cross_init = false;
    check_cross_begin_num = match_cfg.check_cross_begin_num;
    MergeMap_save_dir = match_cfg.MergeMap_save_dir;
    score_voxel_filter.setLeafSize(score_voxel_size, score_voxel_size, score_voxel_size);
}

match::~match(){

}
void match::Publish_global_T(const Eigen::Matrix4f& transformation_matrix){
    pcl::PointCloud<Tran> tran_to_pub;
    Tran tran_point;
    for (int i = 0; i < 4; ++i) {
        Tran tran_point;
        for (int j = 0; j < 4; ++j) {
            tran_point.tran[j] = transformation_matrix(i, j);
        }
        tran_to_pub.push_back(tran_point);
    }
    sensor_msgs::PointCloud2 cloud_msg;
    pcl::toROSMsg(tran_to_pub, cloud_msg);
    cloud_msg.header.frame_id = "uav"; // 设置坐标系
    cloud_msg.header.stamp = ros::Time::now(); // 设置时间戳
    global_T_pub.publish(cloud_msg);
}
float match::score(const CloudPtr& src_pc_, const CloudPtr& ref_pc_, const Eigen::Matrix4f& transformation) {
    CloudPtr transformed_src_(new pcl::PointCloud<pcl::PointXYZ>);
    pcl::transformPointCloud(*src_pc_, *transformed_src_, transformation);

    std::set<std::tuple<int, int, int>> voxel_set_src;
    score_voxel_filter.setInputCloud(transformed_src_);
    score_voxel_filter.filter(*transformed_src_);
    
    // 将体素坐标存入集合
    for (const auto& point : transformed_src_->points) {
        int x = static_cast<int>(std::floor(point.x / score_voxel_size));
        int y = static_cast<int>(std::floor(point.y / score_voxel_size));
        int z = static_cast<int>(std::floor(point.z / score_voxel_size));
        voxel_set_src.emplace(x, y, z);
    }
    CloudPtr downsampled_ref_(new pcl::PointCloud<pcl::PointXYZ>);
    std::set<std::tuple<int, int, int>> voxel_set_ref;
    score_voxel_filter.setInputCloud(ref_pc_);
    score_voxel_filter.filter(*downsampled_ref_);  // 重用 downsampled1
    for (const auto& point : downsampled_ref_->points) {
        int x = static_cast<int>(std::floor(point.x / score_voxel_size));
        int y = static_cast<int>(std::floor(point.y / score_voxel_size));
        int z = static_cast<int>(std::floor(point.z / score_voxel_size));
        voxel_set_ref.emplace(x, y, z);
    }

    float overlap_count = 0.0;
    for (const auto& voxel : voxel_set_src) {
        if (voxel_set_ref.find(voxel) != voxel_set_ref.end()) {
            overlap_count++;
        }
    }
    assert(voxel_set_src.size() != 0 &&  voxel_set_ref.size() != 0);

    return max(overlap_count/voxel_set_src.size(), overlap_count/voxel_set_ref.size());
}
bool match::check_similar_T(const Eigen::Matrix4f& T1, const Eigen::Matrix4f& T2, float angel_esp, float t_esp){
    Eigen::Quaternionf q1(T1.block<3, 3>(0, 0));  // 从旋转矩阵转换为四元数
    Eigen::Quaternionf q2(T2.block<3, 3>(0, 0));

    float cos_theta = std::abs(q1.dot(q2));  // 计算四元数点积的绝对值
    float theta_rad = 2 * std::acos(cos_theta);
    float theta_deg = theta_rad * 180.0 / M_PI;  // 转换为角度
    Eigen::Vector3f delta_t = T1.block<3, 1>(0, 3) - T2.block<3, 1>(0, 3);
    if(check_cross_init && T2 != Eigen::Matrix4f::Identity()){
        cout << "check Angles: " << theta_deg << endl;
        cout << "check delta_t: " << delta_t[0] << " " << delta_t[1] << " " << delta_t[2] << endl;
        outFile_log << "check Angles: " << theta_deg << endl;
        outFile_log << "check delta_t: " << delta_t[0] << " " << delta_t[1] << " " << delta_t[2] << endl;
    }
    return theta_deg < angel_esp && delta_t.head<2>().norm() < t_esp;
    // Eigen::Matrix3f delta_R =  (T1.inverse() * T2).block<3, 3>(0, 0);
    // Eigen::Vector3f eulerAngles;// [roll, pitch, yaw]
    // eulerAngles[0] = std::atan2(delta_R(2, 1), delta_R(2, 2)) * (180.0 / M_PI); // 绕X轴
    // eulerAngles[1] = std::asin(-delta_R(2, 0)) * (180.0 / M_PI);          // 绕Y轴
    // eulerAngles[2] = std::atan2(delta_R(1, 0), delta_R(0, 0)) * (180.0 / M_PI); // 绕Z轴
    // cout << "check eulerAngles: " << eulerAngles[0] << " " << eulerAngles[1] << " " << eulerAngles[2] << endl;
    // cout << "check delta_t: " << delta_t[0] << " " << delta_t[1] << " " << delta_t[2] << endl;
    // if(check_cross_init && T2 != Eigen::Matrix4f::Identity()){
    //     outFile_log << "check eulerAngles: " << eulerAngles[0] << " " << eulerAngles[1] << " " << eulerAngles[2] << endl;
    //     outFile_log << "check delta_t: " << delta_t[0] << " " << delta_t[1] << " " << delta_t[2] << endl;
    // }
    // return abs(eulerAngles.cwiseAbs().maxCoeff() < angel_esp && delta_t.head<2>().norm() < t_esp);
}
bool match::check_single_loop(int geneous, int src_scene_idx, int ref_scene_idx, const Eigen::Matrix4f& final_transformation, Eigen::Matrix4f& check_tran){
    Eigen::Matrix4f src_scene_pose;
    Eigen::Matrix4f ref_scene_pose;
    if(geneous == UAV_GENEOUS)
    {
        src_scene_pose = pc_processor_uav_->get_scene_pose(src_scene_idx);
        ref_scene_pose = pc_processor_uav_->get_scene_pose(ref_scene_idx);
    }
    else{
        src_scene_pose = pc_processor_omni_->get_scene_pose(src_scene_idx);
        ref_scene_pose = pc_processor_omni_->get_scene_pose(ref_scene_idx);
    }
    //ref * trans * src.inv = E 
    check_tran = ref_scene_pose * final_transformation * src_scene_pose.inverse();
    return check_similar_T(check_tran, Eigen::Matrix4f::Identity(), check_angel_esp, check_t_esp);
    // return check_tran.block<3, 1>(0, 3).head<2>().norm() < 10 + singleloop_th_ratio * abs(src_scene_idx - ref_scene_idx);
}
// 欧氏聚类函数
void match::build_check_ts() {
    int size = cross_datas.size();
    cout << cross_datas[size-1].src_geneous << " " <<cross_datas[size-1].src_scene_idx << " to "  << cross_datas[size-1].ref_geneous << " " <<cross_datas[size-1].ref_scene_idx <<  ", cross_datas size: " << size << endl;
    outFile_log << cross_datas[size-1].src_geneous << " " <<cross_datas[size-1].src_scene_idx << " to "  << cross_datas[size-1].ref_geneous << " " <<cross_datas[size-1].ref_scene_idx <<  ", cross_datas size: " << size << endl;
    if(size < check_cross_begin_num)
        return;
    vector<bool> visited(size, false);
    vector<int> labels(size, -1);
    int clusterId = 0;

    for (int i = 0; i < size; ++i) {
        if (visited[i]) continue;

        visited[i] = true;
        vector<int> clusterPoints;
        clusterPoints.push_back(i);
        labels[i] = clusterId;

        // 寻找邻域内的点
        for (int j = 0; j < size; ++j) {
            if (i != j && check_similar_T(cross_datas[i].check_T, cross_datas[j].check_T, check_angel_esp, check_t_esp)) {
                visited[j] = true;
                clusterPoints.push_back(j);
                labels[j] = clusterId;
            }
        }

        // 如果找到的点形成了一个类，则增加类ID
        if (!clusterPoints.empty()) {
            clusterId++;
        }
    }

    // 统计每个类的大小
    map<int, int> clusterSizes;
    for (int label : labels) {
        if (label != -1) {
            clusterSizes[label]++;
        }
    }

    // 找到最大的类的索引
    int maxLabel = -1;
    int maxSize = 0;
    for (const auto& cluster : clusterSizes) {
        if (cluster.second > maxSize) {
            maxSize = cluster.second;
            maxLabel = cluster.first;
        }
    }
    if(maxSize > 0.6 * float(cross_datas.size())){
        for(int i = 0; i < size; i++){
            if(labels[i] == maxLabel){
                assert(cross_datas[i].ref_geneous == UAV_GENEOUS);
                int src_keyframe_idx = pc_processor_uav_->get_keyframe_idx(cross_datas[i].src_scene_idx);
                int ref_keyframe_idx = pc_processor_omni_->get_keyframe_idx(cross_datas[i].ref_scene_idx);
                // Eigen::Matrix4f src_scene_to_odom = pc_processor_uav_->get_scene_to_odom(cross_datas[i].src_scene_idx);
                // Eigen::Matrix4f ref_scene_to_odom = pc_processor_omni_->get_scene_to_odom(cross_datas[i].ref_scene_idx);
                global_optimizer_->add_loop_edge(
                    cross_datas[i].src_geneous, cross_datas[i].src_scene_idx, src_keyframe_idx, 
                    cross_datas[i].ref_geneous, cross_datas[i].ref_scene_idx, ref_keyframe_idx, 
                    cross_datas[i].tran , cross_datas[i].check_T);

                avg_check_t = (cross_loop_num * avg_check_t + cross_datas[i].check_T.block<3, 1>(0, 3))/(cross_loop_num + 1);
                Eigen::Quaternionf current_q(cross_datas[i].check_T.block<3, 3>(0, 0));
                Eigen::Quaternionf avg_q(avg_check_R);
                Eigen::Quaternionf updated_q;
                updated_q.coeffs() = (cross_loop_num * avg_q.coeffs() + current_q.coeffs()) / (cross_loop_num + 1);
                updated_q.normalize();
                avg_check_R = updated_q.toRotationMatrix();
                cross_loop_num++;
                cout << "cross_loop_num: " << cross_loop_num <<endl;
                outFile_log << "cross_loop_num: " << cross_loop_num <<endl;
            }
        }
        check_cross_init = true;
    }
}
bool match::check_cross_loop(int src_geneous, int src_scene_idx, int ref_geneous, int ref_scene_idx, const Eigen::Matrix4f& final_transformation, Eigen::Matrix4f& check_tran){
    Eigen::Matrix4f src_scene_pose;
    Eigen::Matrix4f ref_scene_pose;
    Eigen::Matrix4f registered_tran = final_transformation;
    //在计算check_R、check_t始终保持src_geneous是uav
    if(src_geneous == OMNI_GENEOUS)
    {
        int temp = src_geneous;
        src_geneous = ref_geneous;
        ref_geneous = temp;
        temp = src_scene_idx;
        src_scene_idx = ref_scene_idx;
        ref_scene_idx = temp;
        registered_tran = final_transformation.inverse();
    }
    src_scene_pose = pc_processor_uav_->get_scene_pose(src_scene_idx);
    ref_scene_pose = pc_processor_omni_->get_scene_pose(ref_scene_idx);

    //ref * trans * src.inv 
    check_tran = ref_scene_pose * registered_tran * src_scene_pose.inverse();
    Eigen::Matrix3f check_R = check_tran.block<3, 3>(0, 0);
    Eigen::Vector3f check_t = check_tran.block<3, 1>(0, 3);

    Eigen::Matrix4f avg_check_T = Eigen::Matrix4f::Identity();
    avg_check_T.block<3, 3>(0, 0) = avg_check_R;
    avg_check_T.block<3, 1>(0, 3) = avg_check_t;
    // cout << "check_T: " <<endl;
    // cout << check_tran <<endl;
    // outFile_log << "check_T: " <<endl;
    // outFile_log << check_tran <<endl;
    // cout << "avg_check_T: " <<endl;
    // cout << avg_check_T <<endl;
    // outFile_log << "avg_check_T: " <<endl;
    // outFile_log << avg_check_T <<endl;

    if(!check_cross_init){
        cross_datas.push_back(CrossData(src_geneous, src_scene_idx, ref_geneous, ref_scene_idx, registered_tran, check_tran));
        build_check_ts();
        return false;
    }
    else if(check_similar_T(check_tran, avg_check_T, check_angel_esp, check_t_esp)){
        avg_check_t = (cross_loop_num * avg_check_t + check_t)/(cross_loop_num + 1);
        Eigen::Quaternionf current_q(check_R);
        Eigen::Quaternionf avg_q(avg_check_R);
        Eigen::Quaternionf updated_q;
        updated_q.coeffs() = (cross_loop_num * avg_q.coeffs() + current_q.coeffs()) / (cross_loop_num + 1);
        updated_q.normalize();
        avg_check_R = updated_q.toRotationMatrix();
        if(cross_loop_num > 2*check_cross_begin_num){
            Publish_global_T(avg_check_T);
        }
        cross_loop_num++;
        return true;
    }
    
    return false;
}
void match::CorrsMatrix2EigenMatrix(Eigen::MatrixXf& matches, const std::shared_ptr<pcl::PointCloud<Corr>>& corrs_matrix_) {
    int num_corrs = corrs_matrix_->points.size();
    matches.resize(num_corrs, 6);

    #pragma omp parallel for
    for (int i = 0; i < num_corrs; ++i) {
        // 将特征数据赋值到 Eigen 矩阵中
        for (int j = 0; j < 6; ++j) {
            matches(i, j) = corrs_matrix_->points[i].corr[j];
        }
    }
}
void match::Tran2EigenMatrix(Eigen::Matrix4f& ransac_result, const std::shared_ptr<pcl::PointCloud<Tran>>& tran) {

    for (int i = 0; i < 4; ++i) {
        // 将特征数据赋值到 Eigen 矩阵中
        for (int j = 0; j < 4; ++j) {
            ransac_result(i, j) = tran->points[i].tran[j];
        }
    }
}
void match::sparse_pc_callback_uav(const sensor_msgs::PointCloud2::ConstPtr& sparse_pc_msg){
    CloudPtr pc_ = CloudPtr(new PointCloud);
    pcl::fromROSMsg(*sparse_pc_msg, *pc_);
    assert(pc_->points.size() > 1);
    PointType last_point = pc_->points.back();
    int scene_idx = int(last_point.x);
    pc_->points.pop_back();
    pc_processor_uav_->set_sparse_pc_(scene_idx, pc_);
    cout << "uav scene " << scene_idx << " sub " << pc_->points.size() << " sparse points " << endl;
    outFile_log << "uav scene " << scene_idx << " sub " << pc_->points.size() << " sparse points " << endl;
}
void match::sparse_pc_callback_omni(const sensor_msgs::PointCloud2::ConstPtr& sparse_pc_msg){
    CloudPtr pc_ = CloudPtr(new PointCloud);
    pcl::fromROSMsg(*sparse_pc_msg, *pc_);
    assert(pc_->points.size() > 1);
    PointType last_point = pc_->points.back();
    int scene_idx = int(last_point.x);
    pc_->points.pop_back();
    pc_processor_omni_->set_sparse_pc_(scene_idx, pc_);
    cout << "omni scene " << scene_idx << " sub " << pc_->points.size() << " sparse points " << endl;
    outFile_log << "omni scene " << scene_idx << " sub " << pc_->points.size() << " sparse points " << endl;
}
Eigen::Matrix4f match::run_tcf(const Eigen::MatrixXf& matches){
    // Load correspondences
    MatfD3 src_match = matches.leftCols(3);
    MatfD3 ref_match = matches.rightCols(3);
    // Start registration
    auto tcf_start = std::chrono::high_resolution_clock::now();  // 记录tcf开始时间
    Eigen::Matrix4f initial_transformation = twoStageConsensusFilter(src_match, ref_match, 3 * pf_resolution);
    auto tcf_end = std::chrono::high_resolution_clock::now();  // 记录tcf结束时间
    std::chrono::duration<double> duration_tcf = tcf_end - tcf_start;   // 计算耗时
    // cout << "TCF Runtime: " << duration_tcf.count() << " s.\n";
    // outFile_log << "TCF Runtime: " << duration_tcf.count() << " s.\n";
    return initial_transformation;
}
Eigen::Matrix4f match::run_gicp(const CloudPtr& src_pc_, const CloudPtr& ref_pc_, Eigen::Matrix4f& initial_transformation, float& gicp_fitness){
    auto gicp_start = std::chrono::high_resolution_clock::now();  // 记录gicp开始时间
    gicp.setInputSource(src_pc_);
    gicp.setInputTarget(ref_pc_);
    PointCloud aligned_cloud;
    gicp.align(aligned_cloud, initial_transformation);
    Eigen::Matrix4f final_transformation = gicp.getFinalTransformation();
    gicp_fitness = gicp.getFitnessScore();
    auto gicp_end = std::chrono::high_resolution_clock::now();  // 记录gicp结束时间
    std::chrono::duration<double> duration_gicp = gicp_end - gicp_start;   // 计算耗时
    // cout << "G-ICP Runtime: " << duration_gicp.count() << " s.\n";
    // outFile_log << "G-ICP Runtime: " << duration_gicp.count() << " s.\n";
    return final_transformation;
}
Eigen::Matrix4f match::pose3ToEigen(const gtsam::Pose3& pose) {
    Eigen::Matrix4f mat = Eigen::Matrix4f::Identity();
    Eigen::Matrix3f rotation = pose.rotation().matrix().cast<float>();
    Eigen::Vector3f translation(pose.translation().x(), 
                                pose.translation().y(), 
                                pose.translation().z());
    mat.block<3, 3>(0, 0) = rotation;
    mat.block<3, 1>(0, 3) = translation;
    return mat;
}
// void match::update_all_poses(){
//     gtsam::Key latest_key_uav;
//     int max_idx_uav = -1;
//     gtsam::Key latest_key_omni;
//     int max_idx_omni = -1;
//     for (const auto& key_value : global_optimizer_->isamCurrentEstimate) {
//         gtsam::Key key = key_value.key;
//         gtsam::Symbol symbol(key);

//         if (symbol.chr() == 'A') {
//             int index = symbol.index();
//             if (index > max_idx_uav) {
//                 max_idx_uav = index;
//                 latest_key_uav = key;
//             }
//         }else if (symbol.chr() == 'B'){
//             int index = symbol.index();
//             if (index > max_idx_omni) {
//                 max_idx_omni = index;
//                 latest_key_omni = key;
//             }
//         }
//     }
//     //有问题未修改
//     if(max_idx_uav != -1){
//         gtsam::Pose3 lastest_pose_uav = global_optimizer_->isamCurrentEstimate.at(latest_key_uav).cast<gtsam::Pose3>();
//         Eigen::Matrix4f pose4f_uav_after = pose3ToEigen(lastest_pose_uav);
//         Eigen::Matrix4f pose4f_uav_begin = pc_processor_uav_->get_scene_pose(max_idx_uav);
//         pc_processor_uav_->change_T(pose4f_uav_after * pose4f_uav_begin.inverse());
//     }
//     if(max_idx_omni != -1){
//         gtsam::Pose3 lastest_pose_omni = global_optimizer_->isamCurrentEstimate.at(latest_key_omni).cast<gtsam::Pose3>();
//         Eigen::Matrix4f pose4f_omni_after = pose3ToEigen(lastest_pose_omni);
//         Eigen::Matrix4f pose4f_omni_begin = pc_processor_omni_->get_scene_pose(max_idx_omni);
//         pc_processor_omni_->change_T(pose4f_omni_after * pose4f_omni_begin.inverse());
//     }
// }
void match::corrs_matrix_callback(const sensor_msgs::PointCloud2::ConstPtr& corrs_matrix_msg){
    std::shared_ptr<pcl::PointCloud<Corr>> corrs_matrix_ = std::make_shared<pcl::PointCloud<Corr>>();
    pcl::fromROSMsg(*corrs_matrix_msg, *corrs_matrix_);
    assert(corrs_matrix_->points.size() > 1);
    int src_geneous = int(corrs_matrix_->points.back().corr[0]);
    int src_scene_idx = int(corrs_matrix_->points.back().corr[1]);
    int ref_geneous = int(corrs_matrix_->points.back().corr[2]);
    int ref_scene_idx = int(corrs_matrix_->points.back().corr[3]);
    int src_keyframe_idx;
    int ref_keyframe_idx;
    // Eigen::Matrix4f src_scene_to_odom;
    // Eigen::Matrix4f ref_scene_to_odom;
    corrs_matrix_->points.pop_back();
    Eigen::MatrixXf matches;
    CorrsMatrix2EigenMatrix(matches, corrs_matrix_);
    if(src_geneous != ref_geneous){
        // cout << "for geneous " << src_geneous << " scene " << src_scene_idx 
        //     << " find geneous " << ref_geneous << " scene " << ref_scene_idx 
        //     << " " << matches.rows() << " matches " << endl;
        outFile_log << "for geneous " << src_geneous << " scene " << src_scene_idx 
            << " find geneous " << ref_geneous << " scene " << ref_scene_idx 
            << " " << matches.rows() << " matches " << endl;
    }

    CloudPtr src_pc_ = CloudPtr(new PointCloud);
    if(src_geneous == UAV_GENEOUS){
        *src_pc_ = *pc_processor_uav_->get_scene_pc_(src_scene_idx);
        // *src_pc_ = *pc_processor_uav_->get_dense_pc_(src_scene_idx);
        src_keyframe_idx = pc_processor_uav_->get_keyframe_idx(src_scene_idx);
        // src_scene_to_odom = pc_processor_uav_->get_scene_to_odom(src_scene_idx);
    }else{
        *src_pc_ = *pc_processor_omni_->get_scene_pc_(src_scene_idx);
        // *src_pc_ = *pc_processor_omni_->get_dense_pc_(src_scene_idx);
        src_keyframe_idx = pc_processor_omni_->get_keyframe_idx(src_scene_idx);
        // src_scene_to_odom = pc_processor_omni_->get_scene_to_odom(src_scene_idx);
    }

    CloudPtr ref_pc_ = CloudPtr(new PointCloud);
    if(ref_geneous == UAV_GENEOUS){
        *ref_pc_ = *pc_processor_uav_->get_scene_pc_(ref_scene_idx);
        // *ref_pc_ = *pc_processor_uav_->get_dense_pc_(ref_scene_idx);
        ref_keyframe_idx = pc_processor_uav_->get_keyframe_idx(ref_scene_idx);
        // ref_scene_to_odom = pc_processor_uav_->get_scene_to_odom(ref_scene_idx);
    }else{
        *ref_pc_ = *pc_processor_omni_->get_scene_pc_(ref_scene_idx);
        // *ref_pc_ = *pc_processor_omni_->get_dense_pc_(ref_scene_idx);
        ref_keyframe_idx = pc_processor_omni_->get_keyframe_idx(ref_scene_idx);
        // ref_scene_to_odom = pc_processor_omni_->get_scene_to_odom(ref_scene_idx);
    }
    Eigen::Matrix4f check_tran = Eigen::Matrix4f::Identity();
    if(src_geneous == ref_geneous){//单机回环
        Eigen::Matrix4f initial_transformation = run_tcf(matches);
        // cout << "tcf pose: \n" << initial_transformation << "\n";
        outFile_log << "tcf pose: \n" << initial_transformation << "\n";
        float first_score = score(src_pc_, ref_pc_, initial_transformation);
        // cout << "first score: " << first_score << endl;
        outFile_log << "first score: " << first_score << endl;
        if(first_score < single_loop_first_score_th)
            return;
        float gicp_fitness;
        Eigen::Matrix4f final_transformation = run_gicp(src_pc_, ref_pc_, initial_transformation, gicp_fitness);
        // cout << "G-ICP FitnessScore: " << gicp_fitness << endl;
        outFile_log << "G-ICP FitnessScore: " << gicp_fitness << endl;
        // cout << "G-ICP Transformation matrix: \n" << final_transformation << endl;
        outFile_log << "G-ICP Transformation matrix: \n" << final_transformation << endl;
        if(gicp_fitness > 5)
            return;

        float second_score = score(src_pc_, ref_pc_, final_transformation);
        // cout << "second score: " << second_score << endl;
        outFile_log << "second score: " << second_score << endl;
        if(second_score < single_loop_second_score_th)
            return;
        if(check_single_loop(src_geneous, src_scene_idx, ref_scene_idx, final_transformation, check_tran)){
            auto gtsam_start = std::chrono::high_resolution_clock::now();  // 记录gtsam开始时间
            global_optimizer_->add_loop_edge(
                src_geneous, src_scene_idx, src_keyframe_idx, 
                ref_geneous, ref_scene_idx, ref_keyframe_idx, 
                final_transformation, check_tran);
            if(src_geneous == OMNI_GENEOUS){
                omni_loop_num++;
                cout << "omni_loop_num: " << omni_loop_num << endl;
                outFile_log << "omni_loop_num: " << omni_loop_num << endl;
            }else{
                uav_loop_num++;
                cout << "uav_loop_num: " << uav_loop_num << endl;
                outFile_log << "uav_loop_num: " << uav_loop_num << endl;
            }
            // global_optimizer_->isamUpdate(10);
            // cout << "start update poses!---------------------------------" << endl;
            // outFile_log << "start update poses!----------------------------------------" << endl;
            // update_all_poses();
            auto gtsam_end = std::chrono::high_resolution_clock::now();  // 记录gtsam结束时间
            std::chrono::duration<double> duration_gtsam = gtsam_end - gtsam_start;   // 计算耗时
            // cout << "GTSAM Runtime: " << duration_gtsam.count() << " s.\n";
            // outFile_log << "GTSAM Runtime: " << duration_gtsam.count() << " s.\n";
        }
    }
    else{//多机回环
        Eigen::Matrix4f initial_transformation = run_tcf(matches);
        // cout << "tcf pose: \n" << initial_transformation << "\n";
        outFile_log << "tcf pose: \n" << initial_transformation << "\n";
        float first_score = score(src_pc_, ref_pc_, initial_transformation);
        // cout << "first score: " << first_score << endl;
        outFile_log << "first score: " << first_score << endl;
        if(first_score < cross_loop_first_score_th)
            return;
        float gicp_fitness;
        Eigen::Matrix4f final_transformation = run_gicp(src_pc_, ref_pc_, initial_transformation, gicp_fitness);
        // cout << "G-ICP FitnessScore: " << gicp_fitness << endl;
        // outFile_log << "G-ICP FitnessScore: " << gicp_fitness << endl;
        // cout << "G-ICP Transformation matrix: \n" << final_transformation << endl;
        outFile_log << "G-ICP Transformation matrix: \n" << final_transformation << endl;
        float second_score = score(src_pc_, ref_pc_, final_transformation);
        // cout << "second score: " << second_score << endl;
        outFile_log << "second score: " << second_score << endl;
        if(second_score < cross_loop_second_score_th)
            return;
        if(check_cross_loop(src_geneous, src_scene_idx, ref_geneous, ref_scene_idx, final_transformation, check_tran)){
            auto gtsam_start = std::chrono::high_resolution_clock::now();  // 记录gtsam开始时间
            global_optimizer_->add_loop_edge(
                src_geneous, src_scene_idx, src_keyframe_idx, 
                ref_geneous, ref_scene_idx, ref_keyframe_idx, 
                final_transformation, check_tran);
            cout << "cross_loop_num: " << cross_loop_num << endl;
            outFile_log << "cross_loop_num: " << cross_loop_num << endl;
            global_optimizer_->LM_Optimize();
            // global_optimizer_->isamUpdate(10);
            // cout << "start update poses!---------------------------------" << endl;
            // outFile_log << "start update poses!----------------------------------------" << endl;
            // update_all_poses();
            auto gtsam_end = std::chrono::high_resolution_clock::now();  // 记录gtsam结束时间
            std::chrono::duration<double> duration_gtsam = gtsam_end - gtsam_start;   // 计算耗时
            cout << "GTSAM Runtime: " << duration_gtsam.count() << " s.\n";
            // outFile_log << "GTSAM Runtime: " << duration_gtsam.count() << " s.\n";
        }
    }

}
void match::save_pcd(){
    pcl::PointCloud<pcl::PointXYZRGB>::Ptr map_(new pcl::PointCloud<pcl::PointXYZRGB>);

    for (const auto& key_value : global_optimizer_->isamCurrentEstimate) {
        gtsam::Key key = key_value.key;
        gtsam::Symbol symbol(key);
        gtsam::Pose3 pose3 = global_optimizer_->isamCurrentEstimate.at(key).cast<gtsam::Pose3>();
        Eigen::Matrix4f pose4f = pose3ToEigen(pose3);
        if (symbol.chr() == 'A') {  // UAV 点云
            int index = symbol.index();
            pcl::PointCloud<pcl::PointXYZ>::Ptr uav_cloud = pc_processor_uav_->get_scene_pc_(index);
            pcl::PointCloud<pcl::PointXYZ>::Ptr transformed_uav_cloud(new pcl::PointCloud<pcl::PointXYZ>);
            pcl::transformPointCloud(*uav_cloud, *transformed_uav_cloud, pose4f);
            for (const auto& point : transformed_uav_cloud->points) {
                pcl::PointXYZRGB colored_point;
                colored_point.x = point.x;
                colored_point.y = point.y;
                colored_point.z = point.z;
                colored_point.r = 255;   // 设定为红色
                colored_point.g = 0;
                colored_point.b = 0;
                map_->points.push_back(colored_point);
            }
        } else if (symbol.chr() == 'B') {  // Omni 点云
            int index = symbol.index();
            pcl::PointCloud<pcl::PointXYZ>::Ptr omni_cloud = pc_processor_omni_->get_scene_pc_(index);
            pcl::PointCloud<pcl::PointXYZ>::Ptr transformed_omni_cloud(new pcl::PointCloud<pcl::PointXYZ>);
            pcl::transformPointCloud(*omni_cloud, *transformed_omni_cloud, pose4f);
            for (const auto& point : transformed_omni_cloud->points) {
                pcl::PointXYZRGB colored_point;
                colored_point.x = point.x;
                colored_point.y = point.y;
                colored_point.z = point.z;
                colored_point.r = 0;
                colored_point.g = 0;
                colored_point.b = 255;   // 设定为蓝色
                map_->points.push_back(colored_point);
            }
        }
    }
    pcl::VoxelGrid<pcl::PointXYZRGB> voxel_grid;
    voxel_grid.setInputCloud(map_);
    voxel_grid.setLeafSize(0.2f, 0.2f, 0.2f);  // 设置体素大小，单位为米（调整此值以控制降采样密度）

    pcl::PointCloud<pcl::PointXYZRGB>::Ptr filtered_map(new pcl::PointCloud<pcl::PointXYZRGB>);
    voxel_grid.filter(*filtered_map);

    filtered_map->width = filtered_map->points.size();
    filtered_map->height = 1;  
    filtered_map->is_dense = true;
    std::time_t now = std::time(nullptr);
    std::tm* localTime = std::localtime(&now);
    std::ostringstream oss;
    oss << std::put_time(localTime, "%m-%d_%H-%M");
    string pcd_save_path = MergeMap_save_dir + oss.str() + "-merge.pcd";
    if(filtered_map->points.size() > 0){
        // cout << "pcd points: " << filtered_map->points.size() << endl;
        // pcl::io::savePCDFileASCII(pcd_save_path, *filtered_map);
        // cout << "mergemap has saved to: " << pcd_save_path << endl;
    }
}
void match::trans_callback(const sensor_msgs::PointCloud2::ConstPtr& tran_msg){
    // std::shared_ptr<pcl::PointCloud<Tran>> tran_ = std::make_shared<pcl::PointCloud<Tran>>();
    // pcl::fromROSMsg(*tran_msg, *tran_);
    // assert(tran_->points.size() > 1);
    // int src_geneous = int(tran_->points.back().tran[0]);
    // int src_scene_idx = int(tran_->points.back().tran[1]);
    // int ref_geneous = int(tran_->points.back().tran[2]);
    // int ref_scene_idx = int(tran_->points.back().tran[3]);
    // tran_->points.pop_back();
    // Eigen::Matrix4f ransac_result;
    // Tran2EigenMatrix(ransac_result, tran_);

    // cout << "for geneous " << src_geneous << " scene " << src_scene_idx 
    //     << " find geneous " << ref_geneous << " scene " << ref_scene_idx << endl;
    // outFile_log << "for geneous " << src_geneous << " scene " << src_scene_idx 
    //     << " find geneous " << ref_geneous << " scene " << ref_scene_idx << endl;

    // CloudPtr src_pc_ = CloudPtr(new PointCloud);
    // if(src_geneous == UAV_GENEOUS)
    //     *src_pc_ = *pc_processor_uav_->get_scene_pc_(src_scene_idx);
    // else
    //     *src_pc_ = *pc_processor_omni_->get_scene_pc_(src_scene_idx);

    // CloudPtr ref_pc_ = CloudPtr(new PointCloud);
    // if(ref_geneous == UAV_GENEOUS)
    //     *ref_pc_ = *pc_processor_uav_->get_scene_pc_(ref_scene_idx);
    // else
    //     *ref_pc_ = *pc_processor_omni_->get_scene_pc_(ref_scene_idx);

    // float first_score = score(src_pc_, ref_pc_, ransac_result);
    // cout << "first score: " << first_score << endl;
    // if(first_score < first_score_th)
    //     return;

    // Eigen::Matrix4f final_transformation = run_gicp(src_pc_, ref_pc_, ransac_result);
    // float second_score = score(src_pc_, ref_pc_, final_transformation);
    // cout << "second score: " << second_score << endl;
    // if(second_score < second_score_th)
    //     return;
    // if(src_geneous == ref_geneous && check_single_loop(src_geneous, src_scene_idx, ref_scene_idx, final_transformation)){
    //     auto gtsam_start = std::chrono::high_resolution_clock::now();  // 记录gtsam开始时间
    //     cout << "add single loop factor : geneous " << src_geneous << "  " << src_scene_idx << " to " << ref_scene_idx << endl;
    //     outFile_log << "add single loop factor : geneous " << src_geneous << "  " << src_scene_idx << " to " << ref_scene_idx << endl;
    //     global_optimizer_->add_loop_edge(src_geneous, src_scene_idx, ref_geneous, ref_scene_idx, final_transformation);
    //     cout << "start isamUpdate!----------------------------------------" << endl;
    //     outFile_log << "start isamUpdate!----------------------------------------" << endl;
    //     global_optimizer_->isamUpdate(10);
    //     cout << "start update poses!" << endl;
    //     outFile_log << "start update poses!" << endl;
    //     update_all_poses();
    //     auto gtsam_end = std::chrono::high_resolution_clock::now();  // 记录gtsam结束时间
    //     std::chrono::duration<double> duration_gtsam = gtsam_end - gtsam_start;   // 计算耗时
    //     cout << "GTSAM Runtime: " << duration_gtsam.count() << " s.\n";
    //     outFile_log << "GTSAM Runtime: " << duration_gtsam.count() << " s.\n";
    // }
    // else if(src_geneous != ref_geneous){

    // }
}
