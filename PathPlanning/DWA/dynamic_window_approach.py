import math

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.animation import FuncAnimation, PillowWriter

class Config:
    #机器人参数、采样参数、评价权重
    def __init__(self):

        #speed:
        self.speed_min=0.0    #m/s
        self.speed_max=1.0
        self.yaw_rate_max=math.radians(40.0)    #rad/s 角度转为弧度

        #accelerated speed:
        self.accelerated_speed_max=0.5
        self.yaw_accelerated_speed_max=math.radians(40.0)

        #time:
        self.dt=0.25
        self.predict_time=3.0

        #Objective Function parameter:
        self.heading_weight=0.8
        self.clearance_weight=0.1
        self.velocity_weight=0.1

        #safe parameter:
        self.robot_radius=0.3
        self.safety_margin=0.1
        self.braking_acceleration_max = 0.5  # m/s^2，最大制动减速度
        self.yaw_braking_acceleration_max = math.radians(60.0)
        self.clearance_score_cap = 2.0 

        #goal determination:
        self.goal_tolerance=0.3

        #speed space sampling:
        self.speed_resolution=0.05
        self.yaw_rate_resolution=math.radians(2.0)

        self.max_steps = 900
        self.animation_interval = 100  # ms，每帧显示间隔
        self.save_gif = False
        self.gif_name = "dwa_animation.gif"

def normalize_angle(angle):
    #angel constrain [-pi,pi]
    return math.atan2(math.sin(angle),math.cos(angle))

def motion(state, control, dt):
    new_state = state.copy()

    v = float(control[0])
    omega = float(control[1])
    theta = float(state[2])

    if abs(omega) < 1e-10:
        new_state[0] += v * math.cos(theta) * dt
        new_state[1] += v * math.sin(theta) * dt
    else:
        new_state[0] += (
            v / omega
            * (
                math.sin(theta + omega * dt)
                - math.sin(theta)
            )
        )

        new_state[1] += (
            v / omega
            * (
                math.cos(theta)
                - math.cos(theta + omega * dt)
            )
        )

    new_state[2] = normalize_angle(theta + omega * dt)
    new_state[3] = v
    new_state[4] = omega

    return new_state

def predict_trajectory(initial_state, v, omega, config):

    predicted_state=initial_state.copy()
    trajectory=[predicted_state.copy()]

    #当前已预测时间
    predicted_time=0.0

    while predicted_time<config.predict_time:
        control=np.array([v,omega])

        predicted_state=motion(predicted_state,control,config.dt)

        trajectory.append(predicted_state.copy())

        predicted_time+=config.dt

    return np.array(trajectory)

def calculate_dynamic_window(state, config):

    #robot hardware allow speed
    hardware_window=[
        config.speed_min,
        config.speed_max,
        -config.yaw_rate_max,
        config.yaw_rate_max
    ]

    current_v=state[3]
    current_omega=state[4]

    #根据当前速度和加速度限制计算下一周期可达范围
    acceleration_window=[
        current_v-config.accelerated_speed_max*config.dt,
        current_v+config.accelerated_speed_max*config.dt,
        current_omega-config.yaw_accelerated_speed_max*config.dt,
        current_omega+config.yaw_accelerated_speed_max*config.dt
    ]

    dynamic_window = [
        max(hardware_window[0], acceleration_window[0]),
        min(hardware_window[1], acceleration_window[1]),
        max(hardware_window[2], acceleration_window[2]),
        min(hardware_window[3], acceleration_window[3])
    ]

    return np.array(dynamic_window)

def sample_interval_with_endpoint(minimum, maximum, resolution):
    #sampling in [minimum,maximum]
    if minimum > maximum:
        return np.array([])

    values=np.arange(
        minimum,
        maximum+resolution*0.5,
        resolution
    )    

    # 删除因浮点误差而略微超出上界的采样点
    values = values[values <= maximum + 1e-10]

    # 如果最后一个采样点不是上界，则补充上界
    if len(values) == 0 or not math.isclose(
        values[-1],
        maximum,
        rel_tol=1e-9,
        abs_tol=1e-10
    ):
        values = np.append(values, maximum)

    return values

def sample_dynamic_window(dynamic_window, config):

    v_samples=sample_interval_with_endpoint(
        dynamic_window[0],
        dynamic_window[1],
        config.speed_resolution
    )
    omega_samples=sample_interval_with_endpoint(
            dynamic_window[2],
            dynamic_window[3],
            config.yaw_rate_resolution
        )

    controls = []
    # 将每个线速度和每个角速度两两组合
    for v in v_samples:
        for omega in omega_samples:
            controls.append([v,omega])
    return np.array(controls),v_samples,omega_samples

def calculate_trajectory_clearance(trajectory,obstacle_positions,config):
    #计算一条预测轨迹相对于所有障碍物的最小净空距离。
    trajectory_positions=trajectory[:,0:2]

    safe_radius=(config.robot_radius+config.safety_margin)

    min_center_distance=float("inf")

    for position in trajectory_positions:
        differences=obstacle_positions-position
        distances=np.hypot(differences[:,0],differences[:,1])
        current_min_distance=np.min(distances)
        if current_min_distance<min_center_distance:
            min_center_distance=current_min_distance

    min_clearance=min_center_distance-safe_radius
    collision=min_clearance<=0.0

    return min_clearance,collision

def calculate_curvature_clearance(state, v, omega, obstacle_positions, config):
    """Return arc length to the first obstacle on curvature ``(v, omega)``."""
    safe_radius = config.robot_radius + config.safety_margin
    position = np.asarray(state[:2], dtype=float)

    if len(obstacle_positions) == 0:
        return float("inf")

    offsets = np.asarray(obstacle_positions, dtype=float) - position
    if np.any(np.hypot(offsets[:, 0], offsets[:, 1]) <= safe_radius):
        return 0.0

    if math.isclose(v, 0.0, abs_tol=1e-12):
        return float("inf")

    theta = float(state[2])
    if math.isclose(omega, 0.0, abs_tol=1e-12):
        direction = np.array([math.cos(theta), math.sin(theta)])
        nearest = float("inf")
        for offset in offsets:
            projection = float(np.dot(offset, direction))
            perpendicular_sq = float(np.dot(offset, offset) - projection ** 2)
            if projection >= 0.0 and perpendicular_sq <= safe_radius ** 2:
                entry = projection - math.sqrt(max(0.0, safe_radius ** 2 - perpendicular_sq))
                nearest = min(nearest, max(0.0, entry))
        return nearest

    signed_radius = v / omega
    center = position + np.array([
        -signed_radius * math.sin(theta),
        signed_radius * math.cos(theta)
    ])
    path_radius = abs(signed_radius)
    start_angle = math.atan2(position[1] - center[1], position[0] - center[0])
    turn_sign = 1.0 if omega > 0.0 else -1.0
    nearest = float("inf")

    for obstacle in np.asarray(obstacle_positions, dtype=float):
        center_offset = obstacle - center
        center_distance = float(np.hypot(center_offset[0], center_offset[1]))
        if center_distance > path_radius + safe_radius:
            continue
        if center_distance < abs(path_radius - safe_radius) or math.isclose(center_distance, 0.0):
            continue

        base_angle = math.atan2(center_offset[1], center_offset[0])
        cosine = (
            path_radius ** 2 + center_distance ** 2 - safe_radius ** 2
        ) / (2.0 * path_radius * center_distance)
        angle_offset = math.acos(max(-1.0, min(1.0, cosine)))

        for intersection_angle in (base_angle - angle_offset, base_angle + angle_offset):
            swept_angle = (turn_sign * (intersection_angle - start_angle)) % (2.0 * math.pi)
            nearest = min(nearest, path_radius * swept_angle)

    return nearest

def calculate_stopping_distance(speed, braking_acceleration):
    return abs(speed) ** 2 / (2.0 * braking_acceleration)

def predict_braking_state(initial_state, v, omega, config):
    """先执行下一周期，再以最大线/角减速度制停。"""
    state = motion(initial_state, np.array([v, omega]), config.dt)
    current_v = float(v)
    current_omega = float(omega)

    while not (
        math.isclose(current_v, 0.0, abs_tol=1e-12)
        and math.isclose(current_omega, 0.0, abs_tol=1e-12)
    ):
        step = config.dt
        if not math.isclose(current_v, 0.0, abs_tol=1e-12):
            step = min(step, abs(current_v) / config.braking_acceleration_max)
        if not math.isclose(current_omega, 0.0, abs_tol=1e-12):
            step = min(step, abs(current_omega) / config.yaw_braking_acceleration_max)

        state = motion(state, np.array([current_v, current_omega]), step)
        current_v = math.copysign(
            max(0.0, abs(current_v) - config.braking_acceleration_max * step),
            current_v
        )
        current_omega = math.copysign(
            max(0.0, abs(current_omega) - config.yaw_braking_acceleration_max * step),
            current_omega
        )

    state[3:5] = 0.0
    return state




def evaluate_candidate_clearances(initial_state,controls,obstacle_positions,config):
    #对所有候选控制量生成轨迹，并进行碰撞检测
    candidate_results=[]

    for control in controls:
        v=control[0]
        omega=control[1]

        trajectory=predict_trajectory(initial_state,v,omega,config)
        min_clearance = calculate_curvature_clearance(
            initial_state, v, omega, obstacle_positions, config
        )
        collision = min_clearance <= 0.0
        braking_distance = calculate_stopping_distance(
            v, config.braking_acceleration_max
        )
        yaw_braking_distance = calculate_stopping_distance(
            omega, config.yaw_braking_acceleration_max
        )
        braking_feasible = (
            braking_distance <= min_clearance
            and yaw_braking_distance <= min_clearance
        )

        # 几何上不碰撞，并且能够及时刹停，才是可接受轨迹
        admissible = (
            not collision
            and braking_feasible
        )

        candidate_results.append({
            "control": control.copy(),
            "trajectory": trajectory,
            "clearance": min_clearance,
            "collision": collision,
            "braking_distance": braking_distance,
            "yaw_braking_distance": yaw_braking_distance,
            "required_stopping_distance": braking_distance,
            "braking_feasible": braking_feasible,
            "admissible": admissible
        })

    return candidate_results

def calculate_heading_score(predicted_state, goal_position):
    #根据轨迹终点朝向和终点到目标的方向计算目标方向得分
    final_state=predicted_state
    final_x=final_state[0]
    final_y=final_state[1]
    final_yaw=final_state[2]

    goal_direction=math.atan2(goal_position[1]-final_y,goal_position[0]-final_x)
    heading_error=abs(normalize_angle(goal_direction-final_yaw))

    heading_score=1.0-heading_error/math.pi

    return heading_score,heading_error


def min_max_normalize(values):
    """
    对一组数值进行最小—最大归一化。

    返回值范围为[0, 1]。
    """

    values = np.asarray(values, dtype=float)

    if len(values) == 0:
        return np.array([])

    minimum = np.min(values)
    maximum = np.max(values)

    # 所有候选值相同时，它们在这一指标上没有差异
    if math.isclose(
        minimum,
        maximum,
        rel_tol=1e-9,
        abs_tol=1e-12
    ):
        return np.ones_like(values)

    return (values - minimum) / (maximum - minimum)

def select_best_trajectory(candidate_results,goal_position,config):
    #对所有可接受候选轨迹进行评价，并选择综合得分最高者
    admissible_results=[result for result in candidate_results if result["admissible"]]
    # 没有任何可接受轨迹
    if len(admissible_results) == 0:
        return None, []

    heading_raw_values = []
    clearance_raw_values = []
    velocity_raw_values = []

    for result in admissible_results:
        control=result["control"]
        predicted_state = predict_braking_state(
            result["trajectory"][0], control[0], control[1], config
        )
        heading_raw,heading_error=calculate_heading_score(predicted_state, goal_position)
        clearance_raw = min(
            result["clearance"],
            config.clearance_score_cap
        )
        velocity_raw = control[0]
        result["heading_error"] = heading_error
        result["heading_raw"] = heading_raw
        result["clearance_raw"] = clearance_raw
        result["velocity_raw"] = velocity_raw

        heading_raw_values.append(heading_raw)
        clearance_raw_values.append(clearance_raw)
        velocity_raw_values.append(velocity_raw)

    # 分别归一化
    heading_normalized = min_max_normalize(
        heading_raw_values
    )

    clearance_normalized = min_max_normalize(
        clearance_raw_values
    )

    velocity_normalized = min_max_normalize(
        velocity_raw_values
    )
    # 计算每条轨迹的综合得分
    for index, result in enumerate(admissible_results):

        result["heading_score"] = (
            heading_normalized[index]
        )

        result["clearance_score"] = (
            clearance_normalized[index]
        )

        result["velocity_score"] = (
            velocity_normalized[index]
        )

        result["total_score"] = (
            config.heading_weight
            * result["heading_score"]

            + config.clearance_weight
            * result["clearance_score"]

            + config.velocity_weight
            * result["velocity_score"]
        )

    # 按综合得分选择最优轨迹
    best_result = max(
        admissible_results,
        key=lambda result: result["total_score"]
    )

    return best_result, admissible_results

def calculate_rotate_away_control(state, obstacle_positions, config):
    """论文实现细节中的 rotate-away 局部极小恢复模式。"""
    if len(obstacle_positions) == 0:
        return np.array([0.0, 0.0])

    offsets = np.asarray(obstacle_positions, dtype=float) - state[:2]
    nearest_offset = offsets[np.argmin(np.hypot(offsets[:, 0], offsets[:, 1]))]
    away_direction = math.atan2(-nearest_offset[1], -nearest_offset[0])
    heading_error = normalize_angle(away_direction - state[2])
    desired_sign = 1.0 if heading_error >= 0.0 else -1.0
    reachable_change = config.yaw_accelerated_speed_max * config.dt
    omega = state[4] + desired_sign * reachable_change
    omega = float(np.clip(omega, -config.yaw_rate_max, config.yaw_rate_max))
    return np.array([0.0, omega])

def dwa_control(state, goal_position, obstacle_positions, config):
    """完成一个DWA规划周期，返回最优控制量及本周期的候选轨迹。"""
    dynamic_window = calculate_dynamic_window(state, config)
    controls, _, _ = sample_dynamic_window(dynamic_window, config)
    candidate_results = evaluate_candidate_clearances(
        state, controls, obstacle_positions, config
    )
    best_result, admissible_results = select_best_trajectory(
        candidate_results, goal_position, config
    )

    has_translational_trajectory = any(
        result["control"][0] > 1e-12
        for result in admissible_results
    )
    if best_result is None or not has_translational_trajectory:
        control = calculate_rotate_away_control(
            state, obstacle_positions, config
        )
        recovery_result = {
            "control": control.copy(),
            "trajectory": predict_trajectory(
                state, control[0], control[1], config
            ),
            "recovery": True
        }
        return control, candidate_results, recovery_result

    return best_result["control"], candidate_results, best_result




#绘图
def plot_initial_environment(robot_state, goal_position, obstacle_positions):
    """绘制机器人初始位置、目标点和障碍物。"""

    plt.figure(figsize=(8, 7))

    # 绘制障碍物
    plt.scatter(
        obstacle_positions[:, 0],
        obstacle_positions[:, 1],
        c="black",
        marker="o",
        s=80,
        label="Obstacles"
    )

    # 绘制目标点
    plt.scatter(
        goal_position[0],
        goal_position[1],
        c="red",
        marker="*",
        s=200,
        label="Goal"
    )

    # 绘制机器人
    plt.scatter(
        robot_state[0],
        robot_state[1],
        c="blue",
        marker="o",
        s=100,
        label="Robot"
    )

    # 绘制机器人朝向
    arrow_length = 0.6

    plt.arrow(
        robot_state[0],
        robot_state[1],
        arrow_length * math.cos(robot_state[2]),
        arrow_length * math.sin(robot_state[2]),
        width=0.04,
        color="blue"
    )

    plt.xlabel("x / m")
    plt.ylabel("y / m")
    plt.title("Initial DWA Environment")
    plt.axis("equal")
    plt.grid(True)
    plt.legend()
    plt.show()

def plot_motion_test(initial_state, config):
    """
    比较不同(v, omega)产生的预测轨迹。
    """

    # 测试用的三组控制量
    test_controls = [
        (0.8, 0.0, "Straight"),
        (0.8, math.radians(30.0), "Turn left"),
        (0.8, math.radians(-30.0), "Turn right")
    ]

    plt.figure(figsize=(8, 7))

    for v, omega, label in test_controls:
        trajectory = predict_trajectory(
            initial_state,
            v,
            omega,
            config
        )

        plt.plot(
            trajectory[:, 0],
            trajectory[:, 1],
            marker="o",
            markersize=3,
            label=label
        )

        # 绘制预测轨迹的终点
        plt.scatter(
            trajectory[-1, 0],
            trajectory[-1, 1],
            s=70
        )

    # 绘制所有轨迹的共同起点
    plt.scatter(
        initial_state[0],
        initial_state[1],
        c="black",
        marker="s",
        s=100,
        label="Start"
    )

    plt.xlabel("x / m")
    plt.ylabel("y / m")
    plt.title("Trajectories Generated by Different Controls")
    plt.axis("equal")
    plt.grid(True)
    plt.legend()
    plt.show()


def plot_candidate_trajectories(
    initial_state,
    goal_position,
    obstacle_positions,
    controls,
    config
):
    """
    为每组候选控制量预测轨迹，并绘制全部候选轨迹。
    """

    plt.figure(figsize=(8, 7))

    # 为每组(v, omega)生成一条预测轨迹
    for control in controls:
        v = control[0]
        omega = control[1]

        trajectory = predict_trajectory(
            initial_state,
            v,
            omega,
            config
        )

        plt.plot(
            trajectory[:, 0],
            trajectory[:, 1],
            color="deepskyblue",
            linewidth=0.8,
            alpha=0.7
        )

    # 绘制机器人当前位置
    plt.scatter(
        initial_state[0],
        initial_state[1],
        c="blue",
        s=100,
        label="Robot",
        zorder=4
    )

    # 绘制机器人初始朝向
    arrow_length = 0.3

    plt.arrow(
        initial_state[0],
        initial_state[1],
        arrow_length * math.cos(initial_state[2]),
        arrow_length * math.sin(initial_state[2]),
        width=0.01,
        color="blue",
        zorder=4
    )

    # 绘制目标点
    plt.scatter(
        goal_position[0],
        goal_position[1],
        c="red",
        marker="*",
        s=200,
        label="Goal",
        zorder=4
    )

    # 绘制障碍物
    plt.scatter(
        obstacle_positions[:, 0],
        obstacle_positions[:, 1],
        c="black",
        s=80,
        label="Obstacles",
        zorder=4
    )

    plt.xlabel("x / m")
    plt.ylabel("y / m")
    plt.title("Candidate Trajectories in the Dynamic Window")
    plt.axis("equal")
    plt.grid(True)
    plt.legend()
    plt.show()

def plot_collision_check_results(
    initial_state,
    goal_position,
    obstacle_positions,
    candidate_results,
    config
):
    """
    绘制候选轨迹的碰撞检测结果：
    蓝色表示安全轨迹，红色表示碰撞轨迹。
    """

    plt.figure(figsize=(8, 7))

    safe_label_added = False
    collision_label_added = False

    for result in candidate_results:
        trajectory = result["trajectory"]
        collision = result["collision"]

        if collision:
            color = "red"
            label = (
                "Collision trajectory"
                if not collision_label_added
                else None
            )
            collision_label_added = True
        else:
            color = "deepskyblue"
            label = (
                "Safe trajectory"
                if not safe_label_added
                else None
            )
            safe_label_added = True

        plt.plot(
            trajectory[:, 0],
            trajectory[:, 1],
            color=color,
            linewidth=0.9,
            alpha=0.75,
            label=label
        )

    # 绘制机器人
    plt.scatter(
        initial_state[0],
        initial_state[1],
        c="blue",
        s=100,
        label="Robot",
        zorder=5
    )

    # 绘制目标
    plt.scatter(
        goal_position[0],
        goal_position[1],
        c="red",
        marker="*",
        s=200,
        label="Goal",
        zorder=5
    )

    # 绘制障碍物中心
    plt.scatter(
        obstacle_positions[:, 0],
        obstacle_positions[:, 1],
        c="black",
        s=80,
        label="Obstacles",
        zorder=5
    )

    # 绘制每个障碍物周围的安全区域
    safe_radius = (
        config.robot_radius
        + config.safety_margin
    )

    axis = plt.gca()

    for obstacle in obstacle_positions:
        safety_circle = plt.Circle(
            obstacle,
            safe_radius,
            color="gray",
            alpha=0.25
        )
        axis.add_patch(safety_circle)

    plt.xlabel("x / m")
    plt.ylabel("y / m")
    plt.title("Collision Check for Candidate Trajectories")
    plt.axis("equal")
    plt.grid(True)
    plt.legend()
    plt.show()

def plot_best_trajectory(
    initial_state,
    goal_position,
    obstacle_positions,
    candidate_results,
    best_result,
    config
):
    """
    绘制所有可接受轨迹和最终选择的最优轨迹。
    """

    plt.figure(figsize=(8, 7))

    # 绘制所有候选轨迹
    for result in candidate_results:
        trajectory = result["trajectory"]

        if result["collision"]:
            color = "red"
            alpha = 0.18

        elif not result["braking_feasible"]:
            color = "orange"
            alpha = 0.25

        else:
            color = "deepskyblue"
            alpha = 0.35

        plt.plot(
            trajectory[:, 0],
            trajectory[:, 1],
            color=color,
            linewidth=0.8,
            alpha=alpha
        )

    # 突出显示最优轨迹
    if best_result is not None:
        best_trajectory = best_result["trajectory"]

        plt.plot(
            best_trajectory[:, 0],
            best_trajectory[:, 1],
            color="green",
            linewidth=3.0,
            label="Best trajectory",
            zorder=5
        )

        plt.scatter(
            best_trajectory[-1, 0],
            best_trajectory[-1, 1],
            c="green",
            marker="s",
            s=80,
            label="Best trajectory endpoint",
            zorder=6
        )

    # 机器人当前位置
    plt.scatter(
        initial_state[0],
        initial_state[1],
        c="blue",
        s=100,
        label="Robot",
        zorder=6
    )

    # 机器人朝向
    arrow_length = 0.3

    plt.arrow(
        initial_state[0],
        initial_state[1],
        arrow_length * math.cos(initial_state[2]),
        arrow_length * math.sin(initial_state[2]),
        width=0.01,
        color="blue",
        zorder=6
    )

    # 目标点
    plt.scatter(
        goal_position[0],
        goal_position[1],
        c="magenta",
        marker="*",
        s=220,
        label="Goal",
        zorder=6
    )

    # 障碍物
    plt.scatter(
        obstacle_positions[:, 0],
        obstacle_positions[:, 1],
        c="black",
        s=80,
        label="Obstacles",
        zorder=6
    )

    # 障碍物安全区域
    safe_radius = (
        config.robot_radius
        + config.safety_margin
    )

    axis = plt.gca()

    for obstacle in obstacle_positions:
        safety_circle = plt.Circle(
            obstacle,
            safe_radius,
            color="gray",
            alpha=0.25
        )
        axis.add_patch(safety_circle)

    plt.xlabel("x / m")
    plt.ylabel("y / m")
    plt.title("DWA Trajectory Evaluation")
    plt.axis("equal")
    plt.grid(True)
    plt.legend()
    plt.show()


def animate_dwa(initial_state, goal_position, obstacle_positions, config):
    """
    循环执行DWA并显示动画：
    浅蓝/橙/红线为当前周期的候选轨迹，绿色为最优预测轨迹，
    蓝色实线为机器人已经实际走过的轨迹。
    """
    state = initial_state.copy()
    actual_trajectory = [state.copy()]
    frames = []

    # 先完成仿真并保存每一帧的数据，保证动画可重复播放和保存。
    for step in range(config.max_steps):
        distance_to_goal = np.hypot(
            state[0] - goal_position[0],
            state[1] - goal_position[1]
        )
        if distance_to_goal <= config.goal_tolerance:
            print(f"到达目标，共执行 {step} 个控制周期。")
            break

        control, candidate_results, best_result = dwa_control(
            state, goal_position, obstacle_positions, config
        )

        frames.append({
            "state": state.copy(),
            "actual_trajectory": np.array(actual_trajectory),
            "candidate_results": candidate_results,
            "best_result": best_result,
            "control": control.copy(),
            "step": step
        })

        if best_result is None:
            print("当前不存在可接受轨迹，机器人停止。")
            break

        # 最优预测轨迹只用于决策；机器人实际仅执行一个dt。
        state = motion(state, control, config.dt)
        actual_trajectory.append(state.copy())
    else:
        print("达到最大仿真步数，尚未进入目标容差范围。")

    # 增加最终状态帧，便于观察机器人最后的位置。
    frames.append({
        "state": state.copy(),
        "actual_trajectory": np.array(actual_trajectory),
        "candidate_results": [],
        "best_result": None,
        "control": np.array([0.0, 0.0]),
        "step": len(actual_trajectory) - 1
    })

    figure, axis = plt.subplots(figsize=(8, 7))
    safe_radius = config.robot_radius + config.safety_margin

    def update(frame_index):
        frame = frames[frame_index]
        current_state = frame["state"]
        axis.clear()

        # 当前周期内的所有候选轨迹。
        for result in frame["candidate_results"]:
            trajectory = result["trajectory"]
            if result["collision"]:
                color, alpha = "red", 0.18
            elif not result["braking_feasible"]:
                color, alpha = "orange", 0.25
            else:
                color, alpha = "deepskyblue", 0.28
            axis.plot(
                trajectory[:, 0], trajectory[:, 1],
                color=color, linewidth=0.8, alpha=alpha
            )

        # 当前周期选中的最优预测轨迹。
        if frame["best_result"] is not None:
            best_trajectory = frame["best_result"]["trajectory"]
            axis.plot(
                best_trajectory[:, 0], best_trajectory[:, 1],
                color="green", linewidth=2.5,
                label="Best predicted trajectory"
            )

        path = frame["actual_trajectory"]
        axis.plot(
            path[:, 0], path[:, 1],
            color="blue", linewidth=2.2, label="Actual trajectory"
        )

        axis.scatter(
            current_state[0], current_state[1],
            c="blue", s=90, label="Robot", zorder=6
        )
        axis.arrow(
            current_state[0], current_state[1],
            0.35 * math.cos(current_state[2]),
            0.35 * math.sin(current_state[2]),
            width=0.015, color="blue", zorder=6
        )
        axis.scatter(
            goal_position[0], goal_position[1],
            c="magenta", marker="*", s=220, label="Goal", zorder=6
        )
        axis.scatter(
            obstacle_positions[:, 0], obstacle_positions[:, 1],
            c="black", s=70, label="Obstacles", zorder=6
        )

        for obstacle in obstacle_positions:
            axis.add_patch(plt.Circle(
                obstacle, safe_radius, color="gray", alpha=0.22
            ))

        control = frame["control"]
        remaining_distance = np.hypot(
            current_state[0] - goal_position[0],
            current_state[1] - goal_position[1]
        )
        axis.set_title(
            "DWA Navigation Animation\n"
            f"step={frame['step']}, v={control[0]:.2f} m/s, "
            f"omega={math.degrees(control[1]):.1f} deg/s, "
            f"distance={remaining_distance:.2f} m"
        )
        axis.set_xlabel("x / m")
        axis.set_ylabel("y / m")
        axis.set_xlim(-1.0, max(9.0, goal_position[0] + 1.0))
        axis.set_ylim(-1.0, max(7.0, goal_position[1] + 1.0))
        axis.set_aspect("equal", adjustable="box")
        axis.grid(True)
        axis.legend(loc="upper left")

    animation = FuncAnimation(
        figure,
        update,
        frames=len(frames),
        interval=config.animation_interval,
        repeat=False
    )

    if config.save_gif:
        animation.save(
            config.gif_name,
            writer=PillowWriter(fps=max(1, round(1000 / config.animation_interval)))
        )
        print("动图已保存为：", config.gif_name)

    plt.show()
    return animation, np.array(actual_trajectory)


if __name__ == "__main__":
    config=Config()

    #robot state : x,y,theta,v,omega
    state=np.array([
        0.0,
        0.0,
        0.0,
        0.0,
        0.0
    ])

    goal=np.array([8.0,6.0])

    obstacles=np.array([
        [2.0,2.0],
        [3.0,3.0],
        [4.0,3.5],
        [5.0,4.0],
        [6.0,5.5],
        [5.0,1.5],
    ])

    animation, actual_trajectory = animate_dwa(
        state,
        goal,
        obstacles,
        config
    )


