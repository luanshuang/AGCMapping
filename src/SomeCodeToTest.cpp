

Pose6D rotationMatrixToPose6D(const Eigen::Matrix4f& rotationMatrix) {
    Pose6D pose;

    // 提取平移部分
    pose.x = rotationMatrix(0, 3);
    pose.y = rotationMatrix(1, 3);
    pose.z = rotationMatrix(2, 3);

    // 提取旋转矩阵并计算欧拉角 (roll, pitch, yaw)
    Eigen::Matrix3f R = rotationMatrix.block<3, 3>(0, 0);

    pose.yaw = atan2(R(1, 0), R(0, 0));     // 偏航角
    pose.pitch = atan2(-R(2, 0), sqrt(R(2, 1) * R(2, 1) + R(2, 2) * R(2, 2))); // 俯仰角
    pose.roll = atan2(R(2, 1), R(2, 2));    // 滚转角

    return pose;
}
void readDataFromFile(const std::string& filename, std::vector<std::pair<double, double>>& pairs, std::vector<Eigen::Matrix4f>& matrices) {
    std::ifstream reader(filename);
    if (!reader) {
        std::cerr << "无法打开文件: " << filename << std::endl;
        return;
    }

    std::string line;
    while (std::getline(reader, line)) {
        // 读取第一行，提取 a 和 b
        double a, b;
        std::istringstream iss(line);
        iss >> a >> b;
        pairs.emplace_back(a, b);

        // 读取接下来的四行，构建 4x4 矩阵
        Eigen::Matrix4f matrix;
        for (int i = 0; i < 4; ++i) {
            if (!std::getline(reader, line)) {
                std::cerr << "读取矩阵行失败!" << std::endl;
                return;
            }
            std::istringstream rowStream(line);
            for (int j = 0; j < 4; ++j) {
                rowStream >> matrix(i, j);
                if (rowStream.fail()) {
                    std::cerr << "读取矩阵元素失败!" << std::endl;
                    return;
                }
            }
        }
        matrices.push_back(matrix);
    }

    reader.close();
}



for(int i=0;i<138;i++){
        Eigen::Matrix4f matrix1;
        if(i > 0){
            std::string file1 = "/home/ls/omni-c35-d/" + std::to_string(i-1) + "_b_pose.txt";
            std::ifstream reader1(file1);
            if (!reader1) {
                std::cerr << "无法打开文件: " << file1 << std::endl;
                return 1;
            }

            for (int row = 0; row < 4; ++row) {
                for (int col = 0; col < 4; ++col) {
                    reader1 >> matrix1(row, col);
                    if (reader1.fail()) {
                        std::cerr << "读取数据失败!" << std::endl;
                        return 1;
                    }
                }
            }
            reader1.close();
        }
        Pose6D from = rotationMatrixToPose6D(matrix1);

        // 读取第二个文件
        std::string file2 = "/home/ls/omni-c35-d/" + std::to_string(i) + "_b_pose.txt";
        std::ifstream reader2(file2);
        if (!reader2) {
            std::cerr << "无法打开文件: " << file2 << std::endl;
            return 1;
        }

        Eigen::Matrix4f matrix2;
        for (int row = 0; row < 4; ++row) {
            for (int col = 0; col < 4; ++col) {
                reader2 >> matrix2(row, col);
                if (reader2.fail()) {
                    std::cerr << "读取数据失败!" << std::endl;
                    return 1;
                }
            }
        }
        reader2.close();
        Pose6D to = rotationMatrixToPose6D(matrix2);
        global_optimizer_->add_odom_factor(1, i-1, i, from, to);
}
std::string file3 = "/home/ls/looptrans.txt";
std::vector<std::pair<double, double>> pairs;
std::vector<Eigen::Matrix4f> matrices;
readDataFromFile(file3, pairs, matrices);
for (size_t i = 0; i < pairs.size(); ++i) {
    std::cout << "Pair " << i << ": a = " << pairs[i].first << ", b = " << pairs[i].second << std::endl;
    // std::cout << "Matrix " << i << ":\n" << matrices[i] << std::endl;
    global_optimizer_->add_loop_edge(1, int(pairs[i].first), 1, int(pairs[i].second), matrices[i]);
}

float match::cosineDistance(const Descriptor& a, const Descriptor& b) {
    float dotProduct = 0.0f;
    float normA = 0.0f;
    float normB = 0.0f;

    for (int i = 0; i < a.size(); ++i) {
        dotProduct += a[i] * b[i];
        normA += a[i] * a[i];
        normB += b[i] * b[i];
    }

    if (normA == 0.0f || normB == 0.0f) {
        return std::numeric_limits<float>::max(); // avoid division by zero
    }

    return 1.0f - (dotProduct / (std::sqrt(normA) * std::sqrt(normB))); // 1 - cosine similarity
}

std::vector<int> match::findNearestNeighbors(const Descriptor& gd, const GD_V& uav_scene_descriptors, 
                                               int end_idx, int num_neighbors) {
    std::vector<std::pair<float, int>> distances;

    // 确保 end_idx 不超过 uav_scene_descriptors 的大小
    end_idx = std::min(end_idx, static_cast<int>(uav_scene_descriptors.size()) - 1);
    distances.reserve(end_idx + 1); // 预分配空间以减少动态分配次数

    #pragma omp parallel
    {
        std::vector<std::pair<float, int>> local_distances;

        #pragma omp for
        for (int i = 0; i <= end_idx; ++i) {
            float distance = cosineDistance(gd, uav_scene_descriptors[i]);
            local_distances.emplace_back(distance, i);
        }

        #pragma omp critical
        {
            distances.insert(distances.end(), local_distances.begin(), local_distances.end());
        }
    }

    // 排序距离并获取最小距离的索引
    std::sort(distances.begin(), distances.end());

    std::vector<int> nearest_indices;
    for (int i = 0; i < std::min(num_neighbors, static_cast<int>(distances.size())); ++i) {
        nearest_indices.push_back(distances[i].second);
    }

    return nearest_indices;
}


Eigen::MatrixXf match::get_corrs_matrix(const Eigen::MatrixXf &src_feats, 
                                         const Eigen::MatrixXf &ref_feats,
                                         CloudPtr src_pc_,
                                         CloudPtr ref_pc_) {
    assert(ref_feats.rows() == ref_pc_->points.size());
    assert(src_feats.rows() == src_pc_->points.size());
    assert(src_feats.cols() == ref_feats.cols());
    // int num_src = src_feats.rows();
    // int num_ref = ref_feats.rows(); // 修正为使用 rows() 获取参考特征的数量
    // int feature_dim = src_feats.cols();
   // // 找到每个参考点的最佳匹配源点索引
    // Eigen::VectorXi best_matches_ref(num_ref);
    // #pragma omp parallel for
    // for (int j = 0; j < num_ref; ++j) {
    //     best_matches_ref(j) = std::distance(corr_scores.row(j).data(),
    //                                          std::max_element(corr_scores.row(j).data(),
    //                                                           corr_scores.row(j).data() + num_src));
    // }

    // // 找到每个源点的最佳匹配参考点索引
    // Eigen::VectorXi best_matches_src(num_src);
    // #pragma omp parallel for
    // for (int i = 0; i < num_src; ++i) {
    //     best_matches_src(i) = std::distance(corr_scores.col(i).data(),
    //                                          std::max_element(corr_scores.col(i).data(),
    //                                                           corr_scores.col(i).data() + num_ref));
    // }

    // // 筛选出对称匹配的点对
    // std::vector<std::pair<int, int>> symmetric_matches;
    // for (int j = 0; j < num_ref; ++j) { // 遍历每个参考点
    //     int i = best_matches_ref(j); // 找到参考点 j 最佳匹配的源点
    //     // 检查是否对称匹配
    //     if (best_matches_src(i) == j) {
    //         symmetric_matches.emplace_back(i, j); // 保存匹配对 (src_index, ref_index)
    //     }
    // }
    // cout << src_feats << endl;
    // cout << "src_feats"<<endl;
    std::vector<std::pair<int, int>> symmetric_matches;
    get_symmetric_matches_cuda(src_feats, ref_feats, symmetric_matches);

    int num_matches = symmetric_matches.size();
    cout << "num_matches:  " << num_matches << endl;

    Eigen::MatrixXf corrs_matrix(num_matches, 6);
    
    // 使用 OpenMP 并行处理生成匹配矩阵
    #pragma omp parallel for
    for (int k = 0; k < num_matches; ++k) {
        int src_index = symmetric_matches[k].first;
        int ref_index = symmetric_matches[k].second;

        // 获取源点的三维坐标
        corrs_matrix(k, 0) = src_pc_->points[src_index].x;
        corrs_matrix(k, 1) = src_pc_->points[src_index].y;
        corrs_matrix(k, 2) = src_pc_->points[src_index].z;

        // 获取参考点的三维坐标
        corrs_matrix(k, 3) = ref_pc_->points[ref_index].x;
        corrs_matrix(k, 4) = ref_pc_->points[ref_index].y;
        corrs_matrix(k, 5) = ref_pc_->points[ref_index].z;
    }
    return corrs_matrix;
}

void match::PC_GD_PF_callback(const sensor_msgs::PointCloud2ConstPtr& feature_msg,
                               const sensor_msgs::PointCloud2ConstPtr& pc_msg) {
    CloudPtr src_pc_ = CloudPtr(new PointCloud);
    pcl::fromROSMsg(*pc_msg, *src_pc_);
    assert(src_pc_->points.size() > 1);
    PointType last_point = src_pc_->points.back();
    int scene_idx = int(last_point.x);
    int frame_idx = int(last_point.y);
    src_pc_->points.pop_back();
    // cout << "scene_idx" << scene_idx << " sub " << src_pc_->points.size() << endl;

    std::shared_ptr<pcl::PointCloud<FEATURE>> feature_cloud_ = std::make_shared<pcl::PointCloud<FEATURE>>();
    pcl::fromROSMsg(*feature_msg, *feature_cloud_);
    assert(feature_cloud_->points.size() > 2);
    Descriptor gd; 
    std::copy(std::begin(feature_cloud_->points[0].feature),
          std::end(feature_cloud_->points[0].feature),
          gd.begin());
    feature_cloud_->points.erase(feature_cloud_->points.begin());
    feature_cloud_->points.pop_back();
    Eigen::MatrixXf src_feats;
    FeatureCloud2EigenMatrix(src_feats, feature_cloud_);
    uav_scene_pfs.push_back(src_feats);

    assert(uav_scene_descriptors.size() == scene_idx);
    auto start = std::chrono::high_resolution_clock::now();  // 记录开始时间
    int num_neighbors = 3;
    int end_idx = uav_scene_descriptors.size()-1;// - pc_processor_uav_->radius / pc_processor_uav_->sample_dis * 2;
    if(end_idx >= 0){
        auto nearest_indices = findNearestNeighbors(gd, uav_scene_descriptors, end_idx, num_neighbors);
        // std::cout << "Nearest indices: ";
        // for (int index : nearest_indices) {
        //     std::cout << index << " ";
        // }
        std::cout << std::endl;
        for(auto near_indice : nearest_indices){
            cout << "near_indice: " << near_indice << endl;
            Eigen::MatrixXf ref_feats = uav_scene_pfs[near_indice];
            std::cout << "src_feats.shape: " << src_feats.rows() << " " << src_feats.cols() <<endl;
            std::cout << "ref_feats.shape: " << ref_feats.rows() << " " << ref_feats.cols() <<endl;
            CloudPtr ref_pc_ = pc_processor_uav_->get_sparse_pc_(near_indice);
            //std::cout<< "ref_pc_->points.size: " << pc_processor_uav_->get_sparse_pc_(near_indice)->points.size() << " "<<endl;
            // Eigen::MatrixXf corrs_matrix = get_corrs_matrix(src_feats, ref_feats, src_pc_, ref_pc_);
            // std::cout << "corrs_matrix.shape :  "<< corrs_matrix.rows() << "    " << corrs_matrix.cols()  << std::endl;

        }
    }
    auto end = std::chrono::high_resolution_clock::now();  // 记录结束时间
    std::chrono::duration<double> duration = end - start;   // 计算耗时
    std::cout << "Register 执行耗时: " << duration.count() << " 秒" << std::endl;  // 打印耗时

    uav_scene_descriptors.push_back(gd);

    pc_processor_uav_->set_scene_pc_feature(scene_idx, src_pc_, feature_cloud_);
    // std::cout<< "scene_vector[0]->sparse_pc_ sizes: " << pc_processor_uav_->get_scene_vector()[0].sparse_pc_->points.size() << " "<<endl;
    // std::cout<< "scene_vector[0]->Scene_pc_ sizes: " << pc_processor_uav_->get_scene_vector()[0].Scene_pc_->points.size() << " "<<endl;
    //std::shared_ptr<Scene> temp_scene_ = std::make_shared<Scene>(pc_processor_uav_->get_scene_vector()[scene_idx]);
    // cout << "DEBUG2:  " << uav_scene_descriptors.size() <<endl;
    // cout << "DEBUG3:  " << temp_scene_->feature_->points.size() << "   " << temp_scene_->sparse_pc_->points.size() <<endl;
}    // Eigen::MatrixXf corr_scores = src_feats * ref_feats.transpose();
    // corr_scores = Eigen::MatrixXf::Constant(num_src, num_ref, 2.0) - 2.0 * corr_scores;
    // corr_scores = corr_scores.cwiseMax(0.0);
 

