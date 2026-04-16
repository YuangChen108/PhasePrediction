#include "planning/tlplanner.h"
using rot_util = rotation_util::RotUtil;

namespace tlplanner{
// ==================== 🚀 预留给 LSTM 的数据接口 ====================
struct ZPredictionRes {
    double intercept_z;               // 截击点的预测高度 (例如 0.08s 后的高度)
    double intercept_vz;              // 截击点的预测垂直速度
    std::vector<double> future_z_seq; // 未来 3.0s 的预测高度序列
};
// ✅ 将 wave_omega 作为一个传参放进来
ZPredictionRes get_external_z_prediction(double current_z, double current_vz, double estimated_T, double total_dur, double dt, double wave_omega) {
    ZPredictionRes res;
    double mock_z_mean = 0.0; 

    double dz0 = current_z - mock_z_mean;
    double vz0 = current_vz;

    // 直接使用传进来的 wave_omega 计算
    res.intercept_z = mock_z_mean + dz0 * std::cos(wave_omega * estimated_T) + (vz0 / wave_omega) * std::sin(wave_omega * estimated_T); 
    res.intercept_vz = -dz0 * wave_omega * std::sin(wave_omega * estimated_T) + vz0 * std::cos(wave_omega * estimated_T); 
    
    int pts_num = std::max(1, (int)(total_dur / dt));
    for (int i = 0; i < pts_num; ++i) {
        double t_future = i * dt;
        double future_z = mock_z_mean + dz0 * std::cos(wave_omega * t_future) + (vz0 / wave_omega) * std::sin(wave_omega * t_future);
        res.future_z_seq.push_back(future_z); 
    }
    return res;
}
// =================================================================

TLPlanner::TLPlanner(std::shared_ptr<parameter_server::ParaeterSerer>& para_ptr):paraPtr_(para_ptr){
    paraPtr_->get_para("Webvis_hz", web_vis_hz_);   
    paraPtr_->get_para("is_use_viewpoint", is_use_viewpoint_);   
    paraPtr_->get_para("plan_estimated_duration", plan_estimated_duration_);   

    paraPtr_->get_para("tracking_dur", tracking_dur_);   
    paraPtr_->get_para("tracking_dt", tracking_dt_); 
    paraPtr_->get_para("tracking_height_expect", tracking_height_expect_); 
    paraPtr_->get_para("tracking_dis_expect", tracking_dis_expect_); 
    paraPtr_->get_para("tracking_angle_expect", tracking_angle_expect_); 
    paraPtr_->get_para("is_with_perception", is_with_perception_); 

    paraPtr_->get_para("land_p_x", land_dp_.x());
    paraPtr_->get_para("land_p_y", land_dp_.y());
    paraPtr_->get_para("land_p_z", land_dp_.z());

    paraPtr_->get_para("land_roll", land_roll_);
    paraPtr_->get_para("land_pitch", land_pitch_);
    paraPtr_->get_para("wave_omega", wave_omega_);

    std::string res_file_name;
    paraPtr_->get_para("res_file_name", res_file_name);
    INFO_MSG_RED("file name: " << res_file_name << ".csv");
    csvWriterPtr_ = std::make_shared<csv_writer::CsvWriter>(res_file_name);
}


TLPlanner::PlanResState TLPlanner::plan_goal(const Odom& init_state_in, const Odom& target_data, TrajData& traj_data){
    //! 3. get inital state
    Eigen::MatrixXd init_state, init_yaw;
    init_state.setZero(3, 3);
    init_yaw.setZero(1, 2);
    init_state.col(0) = init_state_in.odom_p_;
    init_state.col(1) = init_state_in.odom_v_;
    init_state.col(2) = init_state_in.odom_a_;
    init_yaw(0, 0)    = rot_util::quaternion2yaw(init_state_in.odom_q_);
    init_yaw(0, 1)    = init_state_in.odom_dyaw_;

    INFO_MSG("init p: " << init_state.col(0).transpose());
    INFO_MSG("init v: " << init_state.col(1).transpose());
    INFO_MSG("init a: " << init_state.col(2).transpose());
    INFO_MSG("init yaw: " << init_yaw);
    INFO_MSG("tar p: " << target_data.odom_p_.transpose());
    INFO_MSG("tar v: " << target_data.odom_v_.transpose());
    INFO_MSG("tar a: " << target_data.odom_a_.transpose());
    INFO_MSG("tar theta: " << rot_util::quaternion2yaw(target_data.odom_q_));

    //! 4. path search
    Eigen::Vector3d p_start = init_state.col(0);
    std::vector<Eigen::Vector3d> path, way_pts;
    bool generate_new_traj_success = envPtr_->short_astar(p_start, target_data.odom_p_, path); // get a path from current pose to target pose
    if (!generate_new_traj_success) {
        INFO_MSG_RED("[tlplanner] A path fail!");
        return FAIL;
    }

    //! 5. traj opt
    Trajectory<5> traj_goal;
    Eigen::MatrixXd final_state, final_yaw;
    final_state.setZero(3, 4);
    final_yaw.setZero(1, 2);
    final_state.col(0) = path.back();
    final_state.col(1) = target_data.odom_v_;
    final_yaw(0, 0) = rot_util::quaternion2yaw(target_data.odom_q_);
    INFO_MSG("init p: " << init_state.col(0).transpose());
    INFO_MSG("end p: " << final_state.col(0).transpose());

    generate_new_traj_success = trajoptPtr_->generate_traj(init_state, final_state, 2.0, path, traj_goal);
    //todo goal yaw still has problem
    // generate_new_traj_success = trajoptPtr_->generate_traj(init_state, final_state, init_yaw, final_yaw, 2.0, path, traj_goal);

    if (!generate_new_traj_success) {
        INFO_MSG_RED("[tlplanner] Traj opt fail!");
        return FAIL;
    }
    traj_data.traj_d5_ = traj_goal;
    traj_data.state_ = TrajData::D5;

    if (web_vis_hz_ > 0){
        visPtr_->visualize_path(path, "astar");
        visPtr_->visualize_traj(traj_goal, "traj");
    }

    return PLANSUCC;
}

// car tracking plan
TLPlanner::PlanResState TLPlanner::plan_track(const Odom& init_state_in, const Odom& target_data, TrajData& traj_data){
    //! 1. target fix (水平运动预测)
    prediction::State tar;
    double theta = rot_util::quaternion2yaw(target_data.odom_q_);
    
    // 提取船的真实水平线速度
    double v = target_data.odom_v_.head(2).dot(Eigen::Vector2d(cos(theta), sin(theta)));
    
    // 传入小船当前真实的 X,Y,Z 和速度 (Vz 默认为 0)
    prediction::State tar_in(target_data.odom_p_, v, 0.0, 
                             theta, target_data.odom_dyaw_);
                             
    // ❌ 注意：这里绝对不要把 Z 轴加上 tracking_height_expect_！
    // 否则会触发“2米高幽灵巨浪”Bug
                             
    // 运行底层的 CYRA 模型预测 (这一步主要是为了拿准确的 X 和 Y)
    prediction::Predict::CYRA_model(tar_in, plan_estimated_duration_, tar);

    //! 2. prediction (生成预测轨迹并“降维打击”)
    bool generate_new_traj_success;
    std::vector<Eigen::Vector3d> target_predcit;
    
    generate_new_traj_success = prePtr_->predict(tar.p_, tar.v_, 0.0, tar.theta_, tar.omega_, target_predcit, tracking_dur_);

    if (!generate_new_traj_success) {
        INFO_MSG_RED("[tlplanner] Predict fail!");
        return FAIL;
    }
    INFO_MSG("[tlplanner] prediction done");

    // ==================== ✅ 核心“压路机”魔法 ====================
    // 我们锁定一个绝对平滑的高空 Z 值：小船当前实际高度 + 期望伴飞高度
    // 为了防止飞机在伴飞时产生任何微小的上下抖动，我们直接写死这个平面
    double flat_tracking_z =  tracking_height_expect_;
    
    // 把整条预测轨迹的 Z 轴全部碾平！变成纯粹的 2D 平滑曲线
    for (auto& pt : target_predcit) {
        pt.z() = flat_tracking_z;
    }
    
    // 把端点也修正到同一高度，防止 MINCO 结尾处掉高度
    tar.p_.z() = flat_tracking_z;
    // =============================================================

    //! 3. get inital state
    Eigen::MatrixXd init_state, init_yaw;
    init_state.setZero(3, 3);
    init_yaw.setZero(1, 2);
    init_state.col(0) = init_state_in.odom_p_;
    init_state.col(1) = init_state_in.odom_v_;
    init_state.col(2) = init_state_in.odom_a_;
    init_yaw(0, 0)    = rot_util::quaternion2yaw(init_state_in.odom_q_);
    init_yaw(0, 1)    = init_state_in.odom_dyaw_;

    //! 4. path search (使用抬高后的轨迹去搜路)
    Eigen::Vector3d p_start = init_state.col(0);
    std::vector<Eigen::Vector3d> path, way_pts;
    envPtr_->set_track_angle(tracking_angle_expect_);
    envPtr_->set_track_dis(tracking_dis_expect_);
    
    // ✅ 这里传入 target_predict_high
    generate_new_traj_success = envPtr_->findVisiblePath(p_start, target_predcit, tracking_dt_, way_pts, path, is_use_viewpoint_);
    
    if (!generate_new_traj_success) {
        INFO_MSG_RED("[tlplanner] A path fail!");
        return FAIL;
    }
    
    #ifdef ROS
    if (web_vis_hz_ > 0){
        // 可视化原始的水面轨迹 (方便调试对比)
        visPtr_->visualize_path(target_predcit, "car_predict");
        visPtr_->visualize_pointcloud(target_predcit, "car_predict_pt");
        visPtr_->visualize_path(path, "astar");
        visPtr_->visualize_pointcloud(way_pts, "astar_wpt");
    }
    #endif

    //! 5. traj opt
    Trajectory<5> traj_track;
    Eigen::MatrixXd final_state, final_yaw;
    final_state.setZero(3, 4);
    final_yaw.setZero(1, 2);

    // ✅ 二次保险：清洗 A* 路径，确保所有点都在高空
    for (auto& pt : path) {
        pt.z() = std::max(pt.z(), tracking_height_expect_);
    }
    
    final_state.col(0) = path.back(); // 此时已经是抬高过的了
    final_state.col(1) = Eigen::Vector3d(tar.v_*cos(tar.theta_), tar.v_*sin(tar.theta_), 0.0);
    final_yaw(0, 0) = tar.theta_;
    
    trajoptPtr_->set_track_angle(tracking_angle_expect_);
    trajoptPtr_->set_track_dis(tracking_dis_expect_);

    // 注意：这里传给 MINCO 的 target_predcit 还是原始的（水面的），但这通常只影响可视性权重
    // 如果想要完全一致，这里也可以传 target_predict_high，但前面 path 抬高了就足够了
    generate_new_traj_success = trajoptPtr_->generate_traj(init_state, final_state, init_yaw, final_yaw, 2.0, path, way_pts, target_predcit, traj_track);
    
    if (!generate_new_traj_success) {
        INFO_MSG_RED("[tlplanner] Traj opt fail!");
        return FAIL;
    }

    // ==================== ✅ 事后防钻地检查 ====================
    traj_data.traj_d5_ = traj_track;
    traj_data.state_ = TrajData::D5;
    traj_data.start_time_ = TimeNow(); // 使用 TimeNow()

    if (!valid_cheack(traj_data, TimeNow())) { 
        INFO_MSG_RED("[plan_track] ❌ Trajectory hits WATER! Rejecting.");
        return FAIL; 
    }
    // =========================================================

    Eigen::Vector3d vis_arrow_p1 = tar.p_;
    Eigen::Vector3d vis_arrow_p2 = tar.p_ + 2.0 * Eigen::Vector3d(cos(tracking_angle_expect_), sin(tracking_angle_expect_), 0.0);

    std::vector<std::pair<Eigen::Vector3d, Eigen::Vector3d>> rays;
    double t = 0;
    for (int i = 0; i < (int)target_predcit.size(); ++i){
        rays.emplace_back(target_predcit[i], traj_track.getPos(t));
        t += tracking_dt_;
    }

    BAG(dataManagerPtr_->BagPtr_->write_path_msg("/car_predict", target_predcit));
    BAG(dataManagerPtr_->BagPtr_->write_pointcloud_msg("/car_predict_pt", target_predcit));
    BAG(dataManagerPtr_->BagPtr_->write_path_msg("/astar", path));
    BAG(dataManagerPtr_->BagPtr_->write_traj("/traj", traj_track));
    BAG(dataManagerPtr_->BagPtr_->write_arrow("/track_angle", vis_arrow_p1, vis_arrow_p2));
    BAG(dataManagerPtr_->BagPtr_->write_pairline("/track_rays", rays));

    if (web_vis_hz_ > 0){
        visPtr_->visualize_traj(traj_track, "traj");
        visPtr_->visualize_arrow(vis_arrow_p1, vis_arrow_p2, "/track_angle");
        visPtr_->visualize_pairline(rays, "/track_rays");
    }

    return PLANSUCC;
}

TLPlanner::PlanResState TLPlanner::plan_land(const Odom& init_state_in, const Odom& target_data, TrajData& traj_data, const double& t_replan) {
    auto start_solve = std::chrono::high_resolution_clock::now();

    // ==================== 🧪 实验对照组开关 (Baseline 开关) ====================
    // true:  Baseline 1 (开启XYZ预测，仅为csv占位使用)
    bool use_prediction_logic = true; // 
    // =========================================================================

    //! 1. target fix (水平运动预测)
    prediction::State tar;
    double theta = rot_util::quaternion2yaw(target_data.odom_q_);
    
    // 原始提取速度
    double v = target_data.odom_v_.head(2).dot(Eigen::Vector2d(cos(theta), sin(theta)));
    double omega = target_data.odom_dyaw_;

    // ==================== //! 🛡️ 位置与速度双重锁 (加固版) ====================
    static Eigen::Vector3d last_boat_p = target_data.odom_p_;
    static bool first_frame = true;

    // 先准备一个要传给 tar_in 的位置变量
    Eigen::Vector3d sanitized_p = target_data.odom_p_;
    double pos_jump = (target_data.odom_p_ - last_boat_p).norm();

    // 1. 位置锁：防止瞬移
    if (!first_frame && pos_jump > 0.4) { // 稍微放宽到0.4，适配20Hz左右的波动
        sanitized_p = last_boat_p; 
    } else {
        last_boat_p = target_data.odom_p_;
        first_frame = false;
    }

    // 2. 速度锁：物理限制
    const double MAX_BOAT_V = 1.5; 
    const double MAX_BOAT_OMEGA = 0.5; 
    if (v > MAX_BOAT_V) v = MAX_BOAT_V;
    else if (v < -MAX_BOAT_V) v = -MAX_BOAT_V;

    if (std::abs(omega) > MAX_BOAT_OMEGA) {
        omega = (omega > 0) ? MAX_BOAT_OMEGA : -MAX_BOAT_OMEGA;
    }
    // =======================================================================

    // ✅ 现在使用经过清洗的 sanitized_p 构建状态
    prediction::State tar_in(sanitized_p, v, 0.0, theta, omega);
    
    // 加上降落板相对于船体中心的偏移
    tar_in.p_ = tar_in.p_ + rot_util::yaw2quaternion(tar_in.theta_) * land_dp_;

    // ==================== 🌊 Phase Selection (动态相位选择) ====================
    double estimated_T = plan_estimated_duration_; // 默认兜底时长

    // 1. 设定搜索窗口：例如允许提前 1.5 秒或延后 2.0 秒降落
    double search_min_T = std::max(1.0, plan_estimated_duration_ - 1.5);
    double search_max_T = plan_estimated_duration_ + 2.0;
    double search_dt = 0.05; // 搜索步长
    
    double best_cost = std::numeric_limits<double>::max();
    double optimal_T = plan_estimated_duration_;
    
    double mock_z_mean = 0.0;
    double dz0 = target_data.odom_p_.z() - mock_z_mean;
    double vz0 = target_data.odom_v_.z();

    // 2. 遍历所有可能的时间 T，寻找最安全的降落相位
    for (double T_cand = search_min_T; T_cand <= search_max_T; T_cand += search_dt) {
        double pred_vz = -dz0 * wave_omega_ * std::sin(wave_omega_ * T_cand) + vz0 * std::cos(wave_omega_ * T_cand);
        double pred_z  = mock_z_mean + dz0 * std::cos(wave_omega_ * T_cand) + (vz0 / wave_omega_) * std::sin(wave_omega_ * T_cand);

        double cost = 0.0;
        
        // 🛑 核心规则 1：惩罚向上拍击的相位！甲板往上冲时极其危险
        if (pred_vz > 0.05) {
            cost += pred_vz * 200.0; // 极高惩罚，形成绝对禁区
        } else {
            cost += std::abs(pred_vz) * 5.0; // 稍微奖励下降期（追着甲板落，相对速度小）
        }

        // 🛑 核心规则 2：尽量选波峰 (Z 值比较高的地方)，防止甲板在波谷被浪打湿
        cost += (1.0 - pred_z) * 10.0; 

        // 🛑 核心规则 3：时间代价，T 越接近原本期望的时间越好，防止悬停太久
        cost += std::abs(T_cand - plan_estimated_duration_) * 8.0;

        if (cost < best_cost) {
            best_cost = cost;
            optimal_T = T_cand;
        }
    }
    
    estimated_T = optimal_T; // 将寻找到的最佳时间赋给全局预测时间
    INFO_MSG_GREEN("[Phase Selection] 找到最佳降落时长 (T*): " << estimated_T << "s");


    // ==================== 🚀 预测分支逻辑 (使用 T*) ====================
    bool generate_new_traj_success = true;
    std::vector<Eigen::Vector3d> target_predcit;
    
    // 【Baseline 1】执行 CYRA 预测模型，生成直到 estimated_T 的未来轨迹点阵
    prediction::Predict::CYRA_model(tar_in, estimated_T, tar);
    // ✅ 修正：生成水平点阵的时长必须是 estimated_T，而不是旧的 tracking_dur_
    generate_new_traj_success = prePtr_->predict(tar.p_, tar.v_, 0.0, tar.theta_, tar.omega_, target_predcit, estimated_T);


    if (!generate_new_traj_success) {
        INFO_MSG_RED("[tlplanner] Predict fail!");
        return FAIL;
    }

    // ==================== 🚀 核心：接入外部 Z 轴动态预测 ====================
    double current_boat_z = tar_in.p_.z();
    double current_boat_vz = target_data.odom_v_.z(); 

    // ✅ 修正：传入的计算截击点时间和序列生成时间全部换成 estimated_T
    ZPredictionRes z_pred_result = get_external_z_prediction(
        current_boat_z, 
        current_boat_vz, 
        estimated_T, 
        estimated_T, 
        tracking_dt_,
        wave_omega_
    );

    // 将预测出的未来 Z 轴高度序列注入
    for (size_t i = 0; i < target_predcit.size(); ++i) {
        if (i < z_pred_result.future_z_seq.size()) {
            target_predcit[i].z() = z_pred_result.future_z_seq[i];
        } else {
            target_predcit[i].z() = z_pred_result.future_z_seq.back(); // 兜底保护
        }
    }
    
    tar.p_.z() = z_pred_result.intercept_z;
    double intercept_vz = z_pred_result.intercept_vz;

    // ==================== 路径搜索 (A*) ====================
    Eigen::MatrixXd init_state, init_yaw;
    init_state.setZero(3, 4); // ⬅️ 核心修复：从 3x3 改成 3x4！
    init_yaw.setZero(1, 2);
    init_state.col(0) = init_state_in.odom_p_;
    init_state.col(1) = init_state_in.odom_v_;
    init_state.col(2) = init_state_in.odom_a_;
    init_state.col(3).setZero(); // ⬅️ 新增：补齐第4列，初始 Jerk 设为 0
    
    init_yaw(0, 0)    = rot_util::quaternion2yaw(init_state_in.odom_q_);
    init_yaw(0, 1)    = init_state_in.odom_dyaw_;

    Eigen::Vector3d p_start = init_state.col(0);
    std::vector<Eigen::Vector3d> path, way_pts;
    
    envPtr_->set_track_angle(0.0);
    envPtr_->set_track_dis(0.0);
    
    generate_new_traj_success = envPtr_->findVisiblePath(p_start, target_predcit, tracking_dt_, way_pts, path, is_use_viewpoint_);
    
    if (!generate_new_traj_success) {
        INFO_MSG_RED("[tlplanner] A path fail!");
        return FAIL;
    }

    Trajectory<7> traj_land; 
    
    // 设置降落轨迹的多项式段数 (保证柔性)
    int N_segments = 6; 

    // 调用我们在 traj_opt.h / .cc 里刚加好 optimal_T 的 12 参数究极接口！
    generate_new_traj_success = trajoptPtr_->generate_traj(
        init_state,                // 1. 无人机初始状态
        init_yaw,                  // 2. 无人机初始偏航
        tar_in.p_,                 // 3. 船的当前位置
        target_data.odom_v_,       // 4. 船的当前速度
        tar_in.theta_,             // 5. 船的偏航角
        tar_in.omega_,             // 6. 船的角速度
        target_data.odom_q_,       // 7. 船姿态四元数
        N_segments,                // 8. 多项式段数
        traj_land,                 // 9. 输出轨迹对象
        0.0,                       // 10. t_replan (首次规划传0)
        z_pred_result.intercept_z, // 11. Z轴下限约束
        estimated_T                // 12. 🌟 核心：传给底层的最优相位时间
    );
    
    auto end_solve = std::chrono::high_resolution_clock::now();
    double solve_time_ms = std::chrono::duration<double, std::milli>(end_solve - start_solve).count();

    if (!generate_new_traj_success) {
        INFO_MSG_RED("[tlplanner] Traj opt fail!");
        return FAIL;
    }

    // ==================== 状态机赋值 ====================
    traj_data.traj_d7_ = traj_land;
    traj_data.state_ = TrajData::D7;
    traj_data.start_time_ = TimeNow();

    // ==================== 为了 CSV 日志不报错的计算与占位 ====================
    bool is_use_predict = use_prediction_logic; // 🚀 自动同步 CSV 标志位
    double dist_3d = (init_state_in.odom_p_ - tar_in.p_).norm();
    double dist_xy = (init_state_in.odom_p_.head(2) - tar_in.p_.head(2)).norm();
    // ✅ 修复：由于废弃了硬编码的 final_state，直接从目标的预测数据中提取 CSV 需要记录的值
    // target_p_final 我们使用算好高度的预测目标点
    Eigen::Vector3d target_p_final;
    target_p_final.head(2) = tar.p_.head(2); 
    target_p_final.z() = z_pred_result.intercept_z; 

    // target_v_final 我们使用预测的末端速度
    Eigen::Vector3d target_v_final(tar.v_*cos(tar.theta_), tar.v_*sin(tar.theta_), z_pred_result.intercept_vz);
    
    // target_theta_final 依然是船的偏航角
    double target_theta_final = tar.theta_;
    double target_omega_final = tar.omega_;
    int seg_num = 5;
    double z_offset = 0.0;
    double pred_offset = (target_p_final - tar_in.p_).norm();

    double current_traj_cost = 0.0; 
    if (traj_land.getTotalDuration() > 0.001) {
        double dt = 0.05; 
        double total_dur = traj_land.getTotalDuration();
        for (double t = 0.0; t <= total_dur; t += dt) {
            Eigen::Vector3d jerk = traj_land.getJer(t); 
            current_traj_cost += jerk.squaredNorm() * dt; 
        }
    }
    
    prediction::State tar_now = tar_in;

    // ==================== 📊 CSV 导出 (全过程记录版) ====================
    auto now_chrono = TimeNow();
    auto dur_since_epoch = now_chrono.time_since_epoch();
    double time_sec = std::chrono::duration_cast<std::chrono::microseconds>(dur_since_epoch).count() / 1e6;

    static double run_id = time_sec; 

    static std::ofstream detail_file;
    const std::string file_path = "/home/PhasePrediction/experiments_data/landing_deep_analysis.csv";
    
    std::ifstream check_file(file_path);
    bool file_exists = check_file.good();
    check_file.close();

    if (!detail_file.is_open()) {
        detail_file.open(file_path, std::ios::out | std::ios::app);
        if (!file_exists) {
            detail_file << "Run_ID,Time,Is_Predict,Dist_3D,Dist_XY,UAV_X,UAV_Y,UAV_Z,UAV_VX,UAV_VY,UAV_VZ,"
                        << "Boat_X,Boat_Y,Boat_Z,Boat_VX,Boat_VY,Boat_VZ,Target_PX,Target_PY,Target_PZ,"
                        << "Target_VZ,Estimated_T,Seg_Num,Z_Offset,Traj_Duration,Solve_Time_ms,Jerk_Cost,Pred_Offset" << std::endl;
        }
    }
    
    detail_file << std::fixed << std::setprecision(6)
                << run_id << "," << time_sec << "," << (is_use_predict ? 1 : 0) << "," << dist_3d << "," << dist_xy << ","
                << init_state_in.odom_p_.x() << "," << init_state_in.odom_p_.y() << "," << init_state_in.odom_p_.z() << ","
                << init_state_in.odom_v_.x() << "," << init_state_in.odom_v_.y() << "," << init_state_in.odom_v_.z() << ","
                << tar_now.p_.x() << "," << tar_now.p_.y() << "," << tar_now.p_.z() << ","
                << target_data.odom_v_.x() << "," << target_data.odom_v_.y() << "," << target_data.odom_v_.z() << ","
                << target_p_final.x() << "," << target_p_final.y() << "," << target_p_final.z() << ","
                << target_v_final.z() << "," << estimated_T << "," << seg_num << "," << z_offset << ","
                << traj_land.getTotalDuration() << "," 
                << solve_time_ms << "," << current_traj_cost << "," << pred_offset << std::endl;
    detail_file.flush();

    // ==================== 7. Bag 与 Web 记录 ====================
    csvWriterPtr_->set_target_state(target_p_final, target_v_final, target_theta_final, target_omega_final);

    std::string plan_path = "/home/PhasePrediction/experiments_data/planned_traj.csv";
    std::ofstream plan_file(plan_path, std::ios::out); 
    if (plan_file.is_open()) {
        plan_file << "Time,UAV_Plan_X,UAV_Plan_Y,UAV_Plan_Z,UAV_Plan_VX,UAV_Plan_VY,UAV_Plan_VZ\n";
        for (double t = 0; t <= traj_land.getTotalDuration(); t += 0.05) {
            Eigen::Vector3d p = traj_land.getPos(t);
            Eigen::Vector3d v = traj_land.getVel(t);
            plan_file << t << "," << p.x() << "," << p.y() << "," << p.z() << ","
                      << v.x() << "," << v.y() << "," << v.z() << "\n";
        }
        plan_file.close();
    }

    std::vector<std::pair<Eigen::Vector3d, Eigen::Vector3d>> rays;
    double t = 0;
    for (int i = 0; i < (int)target_predcit.size(); ++i){
        if (t > traj_land.getTotalDuration()) break;
        rays.emplace_back(target_predcit[i], traj_land.getPos(t));
        t += tracking_dt_;
    }

    BAG(dataManagerPtr_->BagPtr_->write_path_msg("/car_predict", target_predcit));
    BAG(dataManagerPtr_->BagPtr_->write_pointcloud_msg("/car_predict_pt", target_predcit));
    BAG(dataManagerPtr_->BagPtr_->write_path_msg("/astar", path));
    BAG(dataManagerPtr_->BagPtr_->write_traj("/traj", traj_land));
    BAG(dataManagerPtr_->BagPtr_->write_pairline("/track_rays", rays));

    if (web_vis_hz_ > 0){
        visPtr_->visualize_path(target_predcit, "car_predict");
        visPtr_->visualize_pointcloud(target_predcit, "car_predict_pt");
        visPtr_->visualize_path(path, "astar");
        visPtr_->visualize_traj(traj_land, "traj");
        visPtr_->visualize_pairline(rays, "/track_rays");
    }

    return PLANSUCC;
}

bool TLPlanner::valid_cheack(const TrajData& traj_data, const TimePoint& cur_t){
    double t0 = durationSecond(cur_t, traj_data.start_time_);
    t0 = t0 > 0.0 ? t0 : 0.0;
    INFO_MSG("------------valid check");
    for (double t = t0; t < traj_data.getTotalDuration(); t += 0.01){
        Eigen::Vector3d p = traj_data.getPos(t);
        if (gridmapPtr_->isOccupied(p)){
            return false;
        }
    }
    return true;
}

} // namespace tlplanner