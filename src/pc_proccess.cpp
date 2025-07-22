#include <optimizer.h>
#include <pc_proccess.h>
using namespace std;

pc_proccess::pc_proccess(ros::NodeHandle &nh, SceneCfg& scene_cfg)
    : cloud_sub(nh, scene_cfg.sub_lidar_topic, 100),
    odom_sub(nh, scene_cfg.sub_odom_topic, 100),
    sync_PC_ODOM(PC_ODOM(1000), cloud_sub, odom_sub),
    cloud_scene_pub(nh.advertise<sensor_msgs::PointCloud2>(scene_cfg.pub_scene_topic, 20)),
    odom_after_loop_pub(nh.advertise<nav_msgs::Odometry>(scene_cfg.pub_odom_topic, 20)),
    geneous(scene_cfg.geneous)
{
    scene_vector = {};
    sync_PC_ODOM.registerCallback(boost::bind(&pc_proccess::PC_ODOM_callback, this, _1, _2));

    queue_length = scene_cfg.queue_length;
    last_scene.scene_pose = Eigen::Matrix4f::Identity();
    last_scene.scene_idx = -1;
    radius = scene_cfg.radius;
    DownSampleSize_xy = scene_cfg.DownSampleSize_xy;
    DownSampleSize_z = scene_cfg.DownSampleSize_z;
    blind = scene_cfg.blind;
    ground_remove = scene_cfg.ground_remove;
    groud_remove_resolution = scene_cfg.groud_remove_resolution;
    groud_remove_th = scene_cfg.groud_remove_th; // omni 2 uav 4
    sample_dis = scene_cfg.sample_dis;
    Scene_circle = scene_cfg.Scene_circle;
    frame_id = -1;
    delta_T = Eigen::Matrix4f::Identity();
    currkeypose_scene2odom = Eigen::Matrix4f::Identity();
    downSizeFilter.setLeafSize(DownSampleSize_xy, DownSampleSize_xy, DownSampleSize_z);
    downSizeFilter_dense.setLeafSize(0.1, 0.1, 0.1);
    init_z = scene_cfg.init_z;
    data_save_en = scene_cfg.data_save_en;
    data_save_dir = scene_cfg.data_save_dir;

    gicp.setMaximumOptimizerIterations(50); // 设置最大迭代次数
    gicp.setTransformationEpsilon(1e-6);    // 设置变换收敛阈值
    gicp.setMaxCorrespondenceDistance(0.2);
}
pc_proccess::~pc_proccess(){}

Eigen::Matrix4f pose6f_to_matrix(const Pose6F& pose) {
    // 创建 4x4 矩阵，初始化为单位矩阵
    Eigen::Matrix4f T = Eigen::Matrix4f::Identity();

    // 将欧拉角 (roll, pitch, yaw) 转换为旋转矩阵
    Eigen::AngleAxisf rollAngle(pose.roll, Eigen::Vector3f::UnitX());  // 绕 X 轴旋转
    Eigen::AngleAxisf pitchAngle(pose.pitch, Eigen::Vector3f::UnitY());  // 绕 Y 轴旋转
    Eigen::AngleAxisf yawAngle(pose.yaw, Eigen::Vector3f::UnitZ());  // 绕 Z 轴旋转

    // 组合旋转矩阵 (可以通过乘法顺序改变旋转顺序)
    Eigen::Matrix3f rotationMatrix = (yawAngle * pitchAngle * rollAngle).toRotationMatrix();

    // 将旋转矩阵放入 4x4 矩阵的左上角
    T.block<3, 3>(0, 0) = rotationMatrix;

    // 填充平移量 (x, y, z) 到矩阵的最后一列
    T(0, 3) = pose.x;
    T(1, 3) = pose.y;
    T(2, 3) = pose.z;

    return T;
}
void pc_proccess::PublishPointCloud() {
    sensor_msgs::PointCloud2 cloud_msg;
    PointCloud scene_to_pub = *curr_scene.Scene_pc_;
    PointType frame_idx_point(float(curr_scene.scene_idx), float(curr_scene.keyframe_idx), float(curr_scene.geneous));
    scene_to_pub.points.push_back(frame_idx_point);
    PointType position_point(curr_scene.scene_pose(0, 3), curr_scene.scene_pose(1, 3), curr_scene.scene_pose(2, 3));
    scene_to_pub.points.push_back(position_point);
    scene_to_pub.width = scene_to_pub.points.size();
    scene_to_pub.height = 1;
    pcl::toROSMsg(scene_to_pub, cloud_msg);
    cloud_msg.header.frame_id = "body"; // 设置坐标系
    cloud_msg.header.stamp = ros::Time::now(); // 设置时间戳
    cloud_scene_pub.publish(cloud_msg); // 发布点云
}
// void pc_proccess::PublishOdomAfterLoop() {
//     double x = current_odom.pose.pose.position.x;
//     double y = current_odom.pose.pose.position.y;
//     double z = current_odom.pose.pose.position.z;
//     // 提取四元数
//     double qx = current_odom.pose.pose.orientation.x;
//     double qy = current_odom.pose.pose.orientation.y;
//     double qz = current_odom.pose.pose.orientation.z;
//     double qw = current_odom.pose.pose.orientation.w;
//     // 将四元数转换为旋转矩阵
//     Eigen::Quaternionf quat(qw, qx, qy, qz);
//     Eigen::Matrix3f R = quat.toRotationMatrix();
//     // 将位姿转换为列向量
//     Eigen::Vector4f position(x, y, z, 1.0); // 齐次坐标
//     // 应用变换
//     Eigen::Vector4f new_position = delta_T * position; // 变换后的位置
//     // 更新变换后的四元数
//     Eigen::Matrix3f new_R = delta_T.block<3, 3>(0, 0) * R; // 旋转变换
//     // 创建新的四元数
//     Eigen::Quaternionf new_quat(new_R);
//     new_quat.normalize(); // 确保四元数归一化
//     // 填充变换后的odom消息
//     current_odom.pose.pose.position.x = new_position(0);
//     current_odom.pose.pose.position.y = new_position(1);
//     current_odom.pose.pose.position.z = new_position(2);
//     current_odom.pose.pose.orientation.x = new_quat.x();
//     current_odom.pose.pose.orientation.y = new_quat.y();
//     current_odom.pose.pose.orientation.z = new_quat.z();
//     current_odom.pose.pose.orientation.w = new_quat.w();
//     // 发布里程计消息
//     odom_after_loop_pub.publish(current_odom);
// }
void pc_proccess::Directfilter(PointCloud::Ptr origin, double height) {
    // a为x轴滤波参数，b为y轴滤波参数
    pcl::PassThrough<PointType> pass;	 //创建滤波器对象
    pass.setInputCloud(origin);			 //设置待滤波的点云
    pass.setFilterFieldName("x");			 //设置在x轴方向上进行滤波
    pass.setFilterLimits(-radius, radius);			 //设置滤波范围
    pass.setFilterLimitsNegative(false);	 //保留范围
    pass.filter(*origin);					 //滤波并存储

    pass.setInputCloud(origin);			 //设置待滤波的点云
    pass.setFilterFieldName("y");			 //设置在y轴方向上进行滤波
    pass.setFilterLimits(-radius, radius);		 //设置滤波范围
    pass.setFilterLimitsNegative(false);	 //保留范围
    pass.filter(*origin);

    pass.setInputCloud(origin);			 //设置待滤波的点云
    pass.setFilterFieldName("z");			 //设置在z轴方向上进行滤波
    pass.setFilterLimits(-height, height);		 //设置滤波范围
    pass.setFilterLimitsNegative(false);	 //保留范围
    pass.filter(*origin);
}
void pc_proccess::CylinderFilter(PointCloud::Ptr origin, double height) {
    PointCloud::Ptr filtered_cloud(new PointCloud());

    // 使用局部存储在每个线程中进行并行处理
    // 为每个线程创建局部过滤点云
    PointCloud::Ptr local_filtered_cloud(new PointCloud());

    #pragma omp for
    for (int i = 0; i < origin->points.size(); ++i) {
        const auto& point = origin->points[i];
        if (point.z >= -height && point.z <= height) {
            if (point.x * point.x + point.y * point.y < radius * radius) {
                local_filtered_cloud->points.push_back(point);
            }
        }
    }

    // 合并每个线程的结果到主过滤点云中
    filtered_cloud->points.insert(filtered_cloud->points.end(),
                                    local_filtered_cloud->points.begin(),
                                    local_filtered_cloud->points.end());

    // 更新点云
    filtered_cloud->width = filtered_cloud->points.size();
    filtered_cloud->height = 1;
    *origin = *filtered_cloud;
}
void pc_proccess::save_scene() {
    ofstream outfile;
    pcl::PointCloud<pcl::PointXYZI> cloud_xyzi;
    cloud_xyzi.points.resize(curr_scene.Scene_pc_->points.size());
    for (int i = 0; i < curr_scene.Scene_pc_->points.size(); ++i) {
        pcl::PointXYZI point_i;
        point_i.x = curr_scene.Scene_pc_->points[i].x;
        point_i.y = curr_scene.Scene_pc_->points[i].y;
        point_i.z = curr_scene.Scene_pc_->points[i].z;
        point_i.intensity = 1.0f;  // 设置默认的 intensity 值，您可以根据需要进行修改
        cloud_xyzi.points[i] = point_i;
    }

    cloud_xyzi.width = curr_scene.Scene_pc_->width;
    cloud_xyzi.height = curr_scene.Scene_pc_->height;
    cloud_xyzi.is_dense = curr_scene.Scene_pc_->is_dense;

    // pcl::PointCloud<pcl::PointXYZI> cloud_xyzi_dense;
    // cloud_xyzi_dense.points.resize(curr_scene.dense_pc_->points.size());
    // for (int i = 0; i < curr_scene.dense_pc_->points.size(); ++i) {
    //     pcl::PointXYZI point_i;
    //     point_i.x = curr_scene.dense_pc_->points[i].x;
    //     point_i.y = curr_scene.dense_pc_->points[i].y;
    //     point_i.z = curr_scene.dense_pc_->points[i].z;
    //     point_i.intensity = 1.0f;  // 设置默认的 intensity 值，您可以根据需要进行修改
    //     cloud_xyzi_dense.points[i] = point_i;
    // }

    // cloud_xyzi_dense.width = curr_scene.dense_pc_->width;
    // cloud_xyzi_dense.height = curr_scene.dense_pc_->height;
    // cloud_xyzi_dense.is_dense = curr_scene.dense_pc_->is_dense;
    if(geneous == OMNI_GENEOUS){
        outfile.open(data_save_dir + to_string(curr_scene.scene_idx) + "_b_pose.txt", ios::out);
        outfile << curr_scene.scene_pose;
        pcl::io::savePCDFileASCII(data_save_dir + to_string(curr_scene.scene_idx) + "_b_pc.pcd", cloud_xyzi);
        // pcl::io::savePCDFileASCII(data_save_dir + to_string(curr_scene.scene_idx) + "_b_dense_pc.pcd", cloud_xyzi_dense);
        outfile.close();
    }
    else{
        outfile.open(data_save_dir + to_string(curr_scene.scene_idx) + "_c_pose.txt", ios::out);
        outfile << curr_scene.scene_pose;
        pcl::io::savePCDFileASCII(data_save_dir + to_string(curr_scene.scene_idx) + "_c_pc.pcd", cloud_xyzi);
        // pcl::io::savePCDFileASCII(data_save_dir + to_string(curr_scene.scene_idx) + "_c_dense_pc.pcd", cloud_xyzi_dense);
        outfile.close();
    }
}
void pc_proccess::save_keyframe() {
    ofstream outfile;
    pcl::PointCloud<pcl::PointXYZI> cloud_xyzi;
    cloud_xyzi.points.resize(curr_keyframe.points.size());
    for (int i = 0; i < curr_keyframe.points.size(); ++i) {
        pcl::PointXYZI point_i;
        point_i.x = curr_keyframe.points[i].x;
        point_i.y = curr_keyframe.points[i].y;
        point_i.z = curr_keyframe.points[i].z;
        point_i.intensity = 1.0f;  // 设置默认的 intensity 值，您可以根据需要进行修改
        cloud_xyzi.points[i] = point_i;
    }

    cloud_xyzi.width = curr_keyframe.width;
    cloud_xyzi.height = curr_keyframe.height;
    cloud_xyzi.is_dense = curr_keyframe.is_dense;
    Eigen::Matrix4f pose = Eigen::Matrix4f::Identity();
    pose = curr_scene.scene_pose;
    // pose(0,3) = curr_keypose.x;
    // pose(1,3) = curr_keypose.y;
    // pose(2,3) = curr_keypose.z;
    if(geneous == OMNI_GENEOUS){
        outfile.open(data_save_dir + "/key/" + to_string(keypose_vector.size()-1) + "_b_key_pose.txt", ios::out);
        outfile << pose;
        pcl::io::savePCDFileASCII(data_save_dir + "/key/" + to_string(keypose_vector.size()-1) + "_b_key_pc.pcd", cloud_xyzi);
        outfile.close();
    }
    else{
        outfile.open(data_save_dir + "/key/" + to_string(keypose_vector.size()-1) + "_c_key_pose.txt", ios::out);
        outfile << pose;
        pcl::io::savePCDFileASCII(data_save_dir + "/key/" + to_string(keypose_vector.size()-1) + "_c_key_pc.pcd", cloud_xyzi);
        outfile.close();
    }
}
void pc_proccess::gridFilter(pcl::PointCloud<PointType>::Ptr origin, double resolution, int threshold) {
    // 提取点云坐标
    std::vector<double> x(origin->points.size()), y(origin->points.size());
    for (int i = 0; i < origin->points.size(); ++i) {
        x[i] = origin->points[i].x;
        y[i] = origin->points[i].y;
    }

    // 计算栅格尺寸
    double xMin = *std::min_element(x.begin(), x.end());
    double xMax = *std::max_element(x.begin(), x.end());
    double yMin = *std::min_element(y.begin(), y.end());
    double yMax = *std::max_element(y.begin(), y.end());
    int width = static_cast<int>((xMax - xMin) / resolution) + 1;
    int height = static_cast<int>((yMax - yMin) / resolution) + 1;

    // 创建栅格
    std::vector<std::vector<int>> grid(height, std::vector<int>(width, 0));

    // 将点云投影到xy平面栅格中
    for (int i = 0; i < origin->points.size(); ++i) {
        int col = static_cast<int>((x[i] - xMin) / resolution);
        int row = static_cast<int>((y[i] - yMin) / resolution);
        grid[row][col]++;
    }

    // 根据栅格中的点数筛选点云
    CloudPtr filtered_cloud(new PointCloud());
    for (int i = 0; i < origin->points.size(); ++i) {
        int col = static_cast<int>((x[i] - xMin) / resolution);
        int row = static_cast<int>((y[i] - yMin) / resolution);
        if (grid[row][col] >= threshold) {
            filtered_cloud->points.push_back(origin->points[i]);
        }
    }
    // 更新点云
    filtered_cloud->width = filtered_cloud->points.size();
    filtered_cloud->height = 1;
    *origin=*filtered_cloud;
}
void pc_proccess::norm_pc(PointCloud::Ptr accumulated_cloud){
    // #pragma omp parallel for
    // for (int i = 0; i < accumulated_cloud->points.size(); ++i) {
    //     accumulated_cloud->points[i].x -= curr_scene.scene_pose(0, 3); 
    //     accumulated_cloud->points[i].y -= curr_scene.scene_pose(1, 3); 
    //     accumulated_cloud->points[i].z -= curr_scene.scene_pose(2, 3); 
    //     // accumulated_cloud->points[i].z += init_z;
    // }
    Eigen::Matrix4f transformMatrix = curr_scene.scene_pose.inverse();
    #pragma omp parallel for
    for (auto& point : accumulated_cloud->points) {
        // 将点表示为 4x1 齐次坐标 (x, y, z, 1)
        Eigen::Vector4f homogenous_point(point.x, point.y, point.z, 1.0f);
        Eigen::Vector4f transformed_point = transformMatrix * homogenous_point;

        // 将转换后的点赋值回去
        point.x = transformed_point.x();
        point.y = transformed_point.y();
        point.z = transformed_point.z();
    }
}
void pc_proccess::norm_key_pc(){
    Eigen::Matrix4f transformMatrix = curr_scene.scene_pose.inverse();
    for (auto& point : curr_keyframe.points) {
        // 将点表示为 4x1 齐次坐标 (x, y, z, 1)
        Eigen::Vector4f homogenous_point(point.x, point.y, point.z, 1.0f);
        Eigen::Vector4f transformed_point = transformMatrix * homogenous_point;

        // 将转换后的点赋值回去
        point.x = transformed_point.x();
        point.y = transformed_point.y();
        point.z = transformed_point.z();
    }
    // for (int i = 0; i < curr_keyframe.points.size(); ++i) {
    //     curr_keyframe.points[i].x -= curr_keypose.x; 
    //     curr_keyframe.points[i].y -= curr_keypose.y; 
    //     curr_keyframe.points[i].z -= curr_keypose.z; 
    // }
}
bool pc_proccess::Sample_flag() {
    return (curr_scene.scene_pose.block<2,1>(0,3) - last_scene.scene_pose.block<2,1>(0,3)).norm() > sample_dis;
    // return sqrt((curr_scene.odom3f.x - last_scene.odom3f.x) * (curr_scene.odom3f.x - last_scene.odom3f.x)
    //             + (curr_scene.odom3f.y - last_scene.odom3f.y) * (curr_scene.odom3f.y - last_scene.odom3f.y)) > sample_dis;
}
// Eigen::Vector3f pc_proccess::Quaternion2Euler(Eigen::Quaternionf& q){

//     Eigen::Vector3f angles;
//     // roll (x-axis rotation)
//     double sinr_cosp = 2 * (q.w() * q.x() + q.y() * q.z());
//     double cosr_cosp = 1 - 2 * (q.x() * q.x() + q.y() * q.y());
//     angles(0) = std::atan2(sinr_cosp, cosr_cosp);

//     // pitch (y-axis rotation)
//     double sinp = 2 * (q.w() * q.y() - q.z() * q.x());
//     if (std::abs(sinp) >= 1)
//         angles(1) = std::copysign(M_PI / 2, sinp); // use 90 degrees if out of range
//     else angles(1) = std::asin(sinp);

//     // yaw (z-axis rotation)
//     double siny_cosp = 2 * (q.w() * q.z() + q.x() * q.y());
//     double cosy_cosp = 1 - 2 * (q.y() * q.y() + q.z() * q.z());
//     angles(2) = std::atan2(siny_cosp, cosy_cosp);

//     return angles;
// }
void pc_proccess::update_curr_scene_pose() {
    // 计算队列中间索引
    int mid_index = pose_queue.size() - queue_length/2;
    // 获取 pose_queue 中间索引处的 odometry
    const nav_msgs::Odometry& mid_pose = pose_queue[mid_index];
    const auto& orientation = mid_pose.pose.pose.orientation;
    const auto& position = mid_pose.pose.pose.position;
    Eigen::Quaterniond quaternion(orientation.w, orientation.x, orientation.y, orientation.z);
    Eigen::Matrix3d rotationMatrix = quaternion.toRotationMatrix();

    curr_scene.timestamp = mid_pose.header.stamp.toSec();
    curr_scene.scene_pose = Eigen::Matrix4f::Identity();
    curr_scene.frame_id = frame_id - queue_length/2;
    // curr_scene.scene_pose.block<3, 3>(0, 0) = rotationMatrix.cast<float>();
    curr_scene.scene_pose.block<3, 1>(0, 3) << position.x, position.y, position.z;

    // curr_scene.scene_to_odom = Eigen::Matrix4f::Identity();
    // curr_scene.scene_to_odom.block<3,3>(0, 0) = rotationMatrix;
    // curr_scene.scene_to_odom.block<3, 1>(0, 3) = Eigen::Vector3f(position.x, position.y, position.z) - rotationMatrix * Eigen::Vector3f(position.x, position.y, position.z);

    curr_keypose.x = position.x;
    curr_keypose.y = position.y;
    curr_keypose.z = position.z;
    // curr_keypose.roll = 0.0;
    // curr_keypose.pitch = 0.0;
    // curr_keypose.yaw = 0.0;
    curr_keypose.timestamp = mid_pose.header.stamp.toSec();
    Eigen::Vector3f eulerAngles = rotationMatrix.eulerAngles(0, 1, 2).cast<float>();
    curr_keypose.roll = eulerAngles[2];
    curr_keypose.pitch = eulerAngles[1];
    curr_keypose.yaw = eulerAngles[0];
    curr_keyframe = point_cloud_queue[mid_index];
    // currkeypose_scene2odom.block<3,3>(0, 0) = rotationMatrix;
    // currkeypose_scene2odom.block<3, 1>(0, 3) = Eigen::Vector3f(position.x, position.y, position.z) - rotationMatrix * Eigen::Vector3f(position.x, position.y, position.z);

}
void pc_proccess::AddNewScene(){
    // 创建一个新的点云用于存储累积结果
   PointCloud::Ptr accumulated_cloud(new PointCloud());
//    PointCloud::Ptr dense_cloud(new PointCloud());

    for (int i = 0; i < point_cloud_queue.size(); ++i) {
        *accumulated_cloud += point_cloud_queue[i];
        // if(std::abs(i - queue_length/2) < queue_length/4){
        //     *dense_cloud += point_cloud_queue[i];
        // }
    }

    downSizeFilter.setInputCloud(accumulated_cloud);
    downSizeFilter.filter(*accumulated_cloud);
    // downSizeFilter_dense.setInputCloud(dense_cloud);
    // downSizeFilter_dense.filter(*dense_cloud);
    norm_pc(accumulated_cloud);
    // norm_pc(dense_cloud);
    if(Scene_circle){
        CylinderFilter(accumulated_cloud, 200);
        // CylinderFilter(dense_cloud, 200);
    }
    else{
        Directfilter(accumulated_cloud, 200);
        // Directfilter(dense_cloud, 200);
    }
    if(ground_remove){
        gridFilter(accumulated_cloud, groud_remove_resolution, groud_remove_th);
        // gridFilter(dense_cloud, groud_remove_resolution, 10*groud_remove_th);
    }
    *curr_scene.Scene_pc_ = *accumulated_cloud;
    // *curr_scene.dense_pc_ = *dense_cloud;
    curr_scene.scene_idx = scene_vector.size();
    curr_scene.keyframe_idx = keypose_vector.size();
    // curr_scene.frame_idx = frame_id - queue_length/2;
    curr_scene.geneous = geneous;
    // Eigen::Matrix4f initial_transformation = Eigen::Matrix4f::Identity();
    // initial_transformation(0, 3) = last_scene.odom3f.x - curr_scene.odom3f.x;
    // initial_transformation(1, 3) = last_scene.odom3f.y - curr_scene.odom3f.y;
    // curr_scene.scene_pose = last_scene.scene_pose * initial_transformation.inverse();
    // Eigen::Matrix4f final_transformation;
    // if(last_scene.scene_idx != -1){
    //     CloudPtr src_pc_ = CloudPtr(new PointCloud);
    //     *src_pc_ = *last_scene.Scene_pc_;
    //     CloudPtr ref_pc_ = CloudPtr(new PointCloud);
    //     *ref_pc_ = *curr_scene.Scene_pc_;
    //     gicp.setInputSource(src_pc_);
    //     gicp.setInputTarget(ref_pc_);
    //     PointCloud aligned_cloud;
    //     gicp.align(aligned_cloud, initial_transformation);
    //     final_transformation = gicp.getFinalTransformation();
    //     if((final_transformation.block<3, 1>(0, 3) - initial_transformation.block<3, 1>(0, 3)).norm() < 2)
    //         curr_scene.scene_pose = last_scene.scene_pose * final_transformation.inverse();
    // }
    if(data_save_en)
        save_scene();
    scene_vector.push_back(curr_scene);
    PublishPointCloud();
}
void pc_proccess::PC_ODOM_callback(const sensor_msgs::PointCloud2ConstPtr& cloud_msg,
                    const nav_msgs::OdometryConstPtr& odom_msg) {         
    frame_id++;
    current_odom = *odom_msg;
    PointCloud cloud;
    pcl::fromROSMsg(*cloud_msg, cloud);
    // if(geneous == UAV_GENEOUS){
    //     Eigen::Matrix4f transform;
    //     transform << 0.996809,  0.000000, -0.079830,  0.266375,
    //                 0.011787,  0.989039,  0.147182,  0.980267,
    //                 0.078955, -0.147653,  0.985883, 13.587683,
    //                 0.000000,  0.000000,  0.000000,  1.000000;
    //     // 提取当前位置和姿态
    //     Eigen::Vector3f position(current_odom.pose.pose.position.x, 
    //                             current_odom.pose.pose.position.y, 
    //                             current_odom.pose.pose.position.z);
    //     Eigen::Quaternionf orientation(current_odom.pose.pose.orientation.w,
    //                                     current_odom.pose.pose.orientation.x,
    //                                     current_odom.pose.pose.orientation.y,
    //                                     current_odom.pose.pose.orientation.z);
        
    //     // 提取变换的旋转矩阵和平移向量
    //     Eigen::Matrix3f rotationMatrix = transform.block<3,3>(0,0);
    //     Eigen::Vector3f translation = transform.block<3,1>(0,3);

    //     // 应用旋转和平移
    //     Eigen::Vector3f newPosition = rotationMatrix * position + translation;
    //     Eigen::Quaternionf newOrientation = orientation * Eigen::Quaternionf(rotationMatrix);

    //     // 将新的位置和姿态更新到 Odometry 消息
    //     current_odom.pose.pose.position.x = newPosition.x();
    //     current_odom.pose.pose.position.y = newPosition.y();
    //     current_odom.pose.pose.position.z = newPosition.z();

    //     // 转换新的四元数为 geometry_msgs::Quaternion 类型
    //     current_odom.pose.pose.orientation.w = newOrientation.w();
    //     current_odom.pose.pose.orientation.x = newOrientation.x();
    //     current_odom.pose.pose.orientation.y = newOrientation.y();
    //     current_odom.pose.pose.orientation.z = newOrientation.z();       

    //     for (int i = 0; i < cloud.size(); ++i) {
    //         pcl::PointXYZ& point = cloud[i];

    //         // 使用旋转矩阵和平移向量变换点
    //         Eigen::Vector3f pointVec(point.x, point.y, point.z);
    //         Eigen::Vector3f transformedPoint = rotationMatrix * pointVec + translation;

    //         // 更新点的位置
    //         point.x = transformedPoint.x();
    //         point.y = transformedPoint.y();
    //         point.z = transformedPoint.z();
    //     }
    // }

    PointCloud tmp_cloud;
    #pragma omp for
    for(int i =0; i < cloud.points.size(); i++){
        if((cloud.points[i].x - current_odom.pose.pose.position.x) * (cloud.points[i].x - current_odom.pose.pose.position.x)
            + (cloud.points[i].y - current_odom.pose.pose.position.y) * (cloud.points[i].y - current_odom.pose.pose.position.y) > blind * blind)
            tmp_cloud.push_back(cloud.points[i]);
    }

    if (point_cloud_queue.size() > queue_length) {
        point_cloud_queue.erase(point_cloud_queue.begin());
        pose_queue.erase(pose_queue.begin());
    }
    point_cloud_queue.push_back(tmp_cloud);
    pose_queue.push_back(current_odom);
    if(frame_id < queue_length/2)
        return;

    update_curr_scene_pose();

    if(Sample_flag()){
        auto AddNewScene_start = std::chrono::high_resolution_clock::now();  // 记录开始时间
        AddNewScene();
        auto AddNewScene_end = std::chrono::high_resolution_clock::now();  // 记录结束时间
        std::chrono::duration<double> AddNewScene_duration = AddNewScene_end - AddNewScene_start;   // 计算耗时
        std::cout << "geneous " << geneous << " scene " << curr_scene.scene_idx << " publish " 
            << curr_scene.Scene_pc_->points.size() << " points, " 
            << " 点云场景预处理执行耗时: " << AddNewScene_duration.count() << " 秒" << std::endl;
        outFile_log << "geneous " << geneous << " scene " << curr_scene.scene_idx << " publish " 
            << curr_scene.Scene_pc_->points.size() << " points, " 
            << " 点云场景预处理执行耗时: " << AddNewScene_duration.count() << " 秒" << std::endl;
        
        int keypose_num = keypose_vector.size();
        global_optimizer_->add_odom_factor(geneous, keypose_num-1, keypose_num, last_keypose, curr_keypose, currkeypose_scene2odom);
        // norm_key_pc();
        keypose_vector.push_back(curr_keypose);
        keyframe_vector.push_back(curr_keyframe);
        // save_keyframe();
        last_keypose = curr_keypose;

        last_scene = curr_scene;
        curr_scene.Scene_pc_ = CloudPtr(new PointCloud);
        curr_scene.sparse_pc_ = CloudPtr(new PointCloud);
        curr_scene.dense_pc_ = CloudPtr(new PointCloud);

        frame_id_log << geneous << " " << keypose_num << " " << frame_id - queue_length/2 << endl;
    } 
    // else if((frame_id - queue_length/2) % 1 == 0){
    //     int keypose_num = keypose_vector.size();
    //     global_optimizer_->add_odom_factor(geneous, keypose_num-1, keypose_num, last_keypose, curr_keypose, currkeypose_scene2odom);
    //     norm_key_pc();
    //     keypose_vector.push_back(curr_keypose);
    //     keyframe_vector.push_back(curr_keyframe);
    //     save_keyframe();
    //     last_keypose = curr_keypose;
    // }
    // PublishOdomAfterLoop();
}
Eigen::Matrix4f pc_proccess::get_scene_pose(int scene_idx){
    return scene_vector[scene_idx].scene_pose;
}
// Eigen::Matrix4f pc_proccess::get_scene_to_odom(int scene_idx){
//     return scene_vector[scene_idx].scene_to_odom;
// }
void pc_proccess::set_sparse_pc_(int scene_idx, const CloudPtr& pc_){
    scene_vector[scene_idx].sparse_pc_->points = pc_->points;
}
std::vector<Scene> pc_proccess::get_scene_vector(){
    return scene_vector;
}
int pc_proccess::get_scene_vector_size(){
    return scene_vector.size();
}
int pc_proccess::get_keyframe_idx(int scene_idx){
    return scene_vector[scene_idx].keyframe_idx;
}
CloudPtr pc_proccess::get_sparse_pc_(int scene_idx){
    return scene_vector[scene_idx].sparse_pc_;
}
CloudPtr pc_proccess::get_scene_pc_(int scene_idx){
    return scene_vector[scene_idx].Scene_pc_;
}
CloudPtr pc_proccess::get_dense_pc_(int scene_idx){
    return scene_vector[scene_idx].dense_pc_;
}
// Eigen::Matrix4f pc_proccess::get_scene_pose4f(int scene_idx){
//     Eigen::Matrix4f pose4f = Eigen::Matrix4f::Identity();
//     pose4f(0, 3) = scene_vector[scene_idx].scene_pose.x;
//     pose4f(1, 3) = scene_vector[scene_idx].scene_pose.y;
//     pose4f(2, 3) = scene_vector[scene_idx].scene_pose.z;
//     return pose4f;
// }
void pc_proccess::change_T(const Eigen::Matrix4f& matrix){
    delta_T = matrix;
}



