import rosbag
import matplotlib.pyplot as plt

bag_path = 'landing_bug_hunt.bag'

# 存储数据的列表
time_boat, z_boat, vz_boat = [], [], []
time_drone, z_drone, vz_drone = [], [], []
time_traj, z_target, vz_target = [], [], []

try:
    with rosbag.Bag(bag_path, 'r') as bag:
        # 获取开始时间作为零点
        start_time = bag.get_start_time()

        for topic, msg, t in bag.read_messages():
            rel_t = t.to_sec() - start_time

            # 1. 真实的船状态
            if topic == '/target/odom':
                time_boat.append(rel_t)
                z_boat.append(msg.pose.pose.position.z)
                vz_boat.append(msg.twist.twist.linear.z)

            # 2. 无人机的真实状态
            elif topic == '/drone0/odom':
                time_drone.append(rel_t)
                z_drone.append(msg.pose.pose.position.z)
                vz_drone.append(msg.twist.twist.linear.z)

            # 3. 传给底层的目标状态 (提取轨迹规划的末端点)
            elif topic == '/drone0/traj':
                # 假设轨迹消息里有 pos 或 position 数组，取最后一点
                # (注意：根据你自定义的 traj 消息结构，可能需要微调这里 msg.pos 的提取方式)
                try:
                    end_pt = msg.pos[-1]  # 假设消息结构中有 pos 数组
                    end_v = msg.vel[-1]   # 假设有 vel 数组
                    time_traj.append(rel_t)
                    z_target.append(end_pt.z)
                    vz_target.append(end_v.z)
                except AttributeError:
                    pass # 如果你的 traj 消息格式不是这样，这段会跳过

    # 开始画图
    fig, axes = plt.subplots(2, 1, figsize=(12, 8), sharex=True)
    fig.suptitle('Bag Analysis: The Double Prediction Bug', fontsize=16)

    # 视图 1：高度博弈
    ax1 = axes[0]
    ax1.plot(time_boat, z_boat, label='Boat_Z (Real)', color='blue', linewidth=2)
    ax1.plot(time_drone, z_drone, label='UAV_Z (Real)', color='red', linewidth=2, linestyle='--')
    if z_target:
        ax1.plot(time_traj, z_target, label='Target_PZ (Ghost Target)', color='green', linewidth=1.5, marker='.')
    ax1.set_ylabel('Height (m)')
    ax1.legend()
    ax1.grid(True)

    # 视图 2：速度对决
    ax2 = axes[1]
    ax2.plot(time_boat, vz_boat, label='Boat_VZ (Real)', color='blue', linewidth=2)
    ax2.plot(time_drone, vz_drone, label='UAV_VZ (Real)', color='red', linewidth=2, linestyle='--')
    if vz_target:
        ax2.plot(time_traj, vz_target, label='Target_VZ (Ghost Target)', color='green', linewidth=1.5, marker='.')
    ax2.set_ylabel('Velocity (m/s)')
    ax2.set_xlabel('Time (s)')
    ax2.legend()
    ax2.grid(True)

    plt.tight_layout()
    plt.savefig('bag_analysis.png', dpi=300)
    print("✅ 成功！请在宿主机打开 bag_analysis.png 查看幽灵 Bug。")

except Exception as e:
    print(f"❌ 发生错误: {e}")