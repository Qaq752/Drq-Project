import math
import matplotlib.pyplot as plt

show_animation = True

class AStarPlanner:
    class Node:
        def __init__(self, x, y, cost, parent_index):
            self.x=x
            self.y=y
            self.cost=cost
            self.parent_index=parent_index
        def __str__(self):
            return (
                str(self.x)
                + ","
                + str(self.y)
                + ","
                + str(self.cost)
                + ","
                + str(self.parent_index)
            )

    def __init__(self, obstacles_x, obstacles_y, grid_size, robot_radius):
        self.grid_size=grid_size
        self.robot_radius=robot_radius
        self.min_x = 0
        self.min_y = 0
        self.max_x = 0
        self.max_y = 0
        self.obstacle_map = None    ##bool map
        self.x_width = 0
        self.y_width = 0

        self.motion=self.get_motion_model()
        print("\n运动模型初始化完成")
        print("动作数量：", len(self.motion))

        for motion in self.motion:
            print(motion)
        self.calc_obstacle_map(obstacles_x, obstacles_y)
        

    def calc_obstacle_map(self, obstacles_x, obstacles_y):
        self.min_x=round(min(obstacles_x))
        self.min_y=round(min(obstacles_y))
        self.max_x=round(max(obstacles_x))
        self.max_y=round(max(obstacles_y))
        self.x_width=round(
            (self.max_x-self.min_x)/self.grid_size
        )
        self.y_width=round(
                    (self.max_y-self.min_y)/self.grid_size
                )

        self.obstacle_map=[
            [False for _ in range(self.y_width)]
            for _ in range(self.x_width)
        ]
        grid_count=0
        obstacle_grid_count=0
        for ix in range(self.x_width):
            x=self.calc_grid_position(ix,self.min_x)
            for iy in range(self.y_width):
                y=self.calc_grid_position(iy,self.min_y)
                grid_count+=1
                for iox,ioy in zip(obstacles_x,obstacles_y):
                    distance=math.hypot(
                        iox-x,ioy-y
                    )
                    if distance <=self.robot_radius:
                        self.obstacle_map[ix][iy]=True
                        obstacle_grid_count+=1
                        break
        print("遍历的网格总数：", grid_count)
        print("障碍物栅格数量：", obstacle_grid_count)

    ##网格下标到实际坐标的转换
    def calc_grid_position(self, index, min_position):
        position =(
            index*self.grid_size+min_position
        )
        return position
    def calc_xy_index(self, position, min_position):

        index = round(
            (position - min_position)
            / self.grid_size
        )

        return index
    def calc_grid_index(self,node):
        grid_index=(
            node.y*self.x_width+node.x
        )
        return grid_index

    ##eight direction motion
    @staticmethod
    def get_motion_model():
        ##[x,y,cost(distance)]
        motion = [
            [1, 0, 1],
            [0, 1, 1],
            [-1, 0, 1],
            [0, -1, 1],
            [-1, -1, math.sqrt(2)],
            [-1, 1, math.sqrt(2)],
            [1, -1, math.sqrt(2)],
            [1, 1, math.sqrt(2)]
        ]
        return motion

    @staticmethod
    def calc_heuristic(n1, n2):
        weight=1.0
        dx=n1.x-n2.x
        dy=n1.y-n2.y
        distance=math.hypot(dx,dy)
        heuristic=weight*distance
        return heuristic

    def calculate_f(self,goal_node,current_node):
        g_cost = current_node.cost

        h_cost = self.calc_heuristic(
            goal_node,
            current_node
        )

        f_cost = g_cost + h_cost

        return f_cost

    def verify_node(self, node):

        # 检查x方向是否超出地图范围
        if node.x < 0:
            return False

        if node.x >= self.x_width:
            return False

        # 检查y方向是否超出地图范围
        if node.y < 0:
            return False

        if node.y >= self.y_width:
            return False

        # 检查该网格是否为障碍物
        if self.obstacle_map[node.x][node.y]:
            return False

        # 通过全部检查
        return True
    
    def planning(self,source_x,source_y,goal_x,goal_y):
        start_node=self.Node(
            self.calc_xy_index(source_x,self.min_x),
            self.calc_xy_index(source_y,self.min_y),
            0.0,
            -1
        )
        goal_node=self.Node(
                    self.calc_xy_index(goal_x,self.min_x),
                    self.calc_xy_index(goal_y,self.min_y),
                    0.0,
                    -1
                )
        open_set={}
        closed_set={}
        start_index=self.calc_grid_index(start_node)
        open_set[start_index]=start_node
        search_count = 0
        found_path=False
        while True:
            # 开放集合为空，说明没有可行路径
            if not open_set:
                print(
                    "开放集合为空，未找到可行路径"
                )
                break
            current_index=min(
                        open_set,
                        key=lambda node_index:
                        self.calculate_f(
                            goal_node,
                            open_set[node_index]
                        )
                    )
            current = open_set[current_index]
            search_count+=1
            # 判断是否到达目标
            if (
                current.x == goal_node.x
                and current.y == goal_node.y
            ):
                print("\n已找到目标节点")

                goal_node.parent_index = (current.parent_index)
                goal_node.cost = current.cost
                found_path=True

                print(
                    "搜索次数：",
                    search_count
                )

                print(
                    "目标路径累计成本：",
                    goal_node.cost
                )

                break

            del open_set[current_index]
            closed_set[current_index]=current

            for motion in self.motion:
                new_node=self.Node(
                            current.x+motion[0],
                            current.y+motion[1],
                            current.cost+motion[2],
                            current_index
                        )
                # 计算新节点的唯一编号
                new_node_index = self.calc_grid_index(
                                new_node)
                # 跳过越界或碰撞节点
                if not self.verify_node(new_node):
                    continue
                # 跳过已经处理过的节点
                if new_node_index in closed_set:
                    continue
                # 第一次发现该节点，直接加入开放集合
                if new_node_index not in open_set:
                    open_set[new_node_index] = new_node

                # 该节点已经在开放集合中
                else:
                    old_node = open_set[new_node_index]
                    # 新路径成本更小时，更新节点
                    if new_node.cost < old_node.cost:
                        open_set[new_node_index] = new_node
        # 搜索失败
        if not found_path:
            return [], []

        rx, ry = self.calc_final_path(
            goal_node,
            closed_set
        )

        return rx, ry

    def calc_final_path(self,goal_node,closed_set):
        rx = [self.calc_grid_position(
                goal_node.x,
                self.min_x)]
        ry = [self.calc_grid_position(
                goal_node.y,
                self.min_y)]
        parent_index = (goal_node.parent_index)
        while parent_index != -1:
            node = closed_set[parent_index]
            x = self.calc_grid_position(
                node.x,
                self.min_x
            )
            y = self.calc_grid_position(
                node.y,
                self.min_y
            )
            rx.append(x)
            ry.append(y)
            parent_index = (node.parent_index)
        rx.reverse()
        ry.reverse()
        return rx, ry


def main():
    source_x = 10.0
    source_y = 10.0
    goal_x=100
    goal_y=100

    grid_size=1
    robot_radius=1

    obstacles_x = []
    obstacles_y = []
    ##地图下、右、上、左边界:
    for i in range(-10,120):
        obstacles_x.append(i)
        obstacles_y.append(-10)
    for i in range(-10,120):
        obstacles_x.append(120)
        obstacles_y.append(i)
    for i in range(-10,120):
        obstacles_x.append(i)
        obstacles_y.append(120)
    for i in range(-10,120):
        obstacles_x.append(-10)
        obstacles_y.append(i)
    # 第一堵内部障碍墙：x = 20
    for i in range(-10, 40):
        obstacles_x.append(20.0)
        obstacles_y.append(i)
    # 第二堵内部障碍墙：x = 40
    for i in range(0, 40):
        obstacles_x.append(40.0)
        obstacles_y.append(60.0 - i)

    a_star=AStarPlanner(obstacles_x,obstacles_y,grid_size,robot_radius)
    rx,ry=a_star.planning(source_x,source_y,goal_x,goal_y)




    # 创建绘图窗口
    plt.figure(
        figsize=(8, 8)
    )

    # 绘制障碍物
    plt.plot(
        obstacles_x,
        obstacles_y,
        ".k",
        label="Obstacle"
    )

    # 绘制起点
    plt.plot(
        source_x,
        source_y,
        "og",
        markersize=8,
        label="Start"
    )

    # 绘制目标点
    plt.plot(
        goal_x,
        goal_y,
        "xb",
        markersize=10,
        markeredgewidth=2,
        label="Goal"
    )

    # 绘制规划路径
    if rx and ry:
        plt.plot(
            rx,
            ry,
            "-r",
            linewidth=2,
            label="A* Path"
        )
    else:

        print(
            "没有找到路径，无法绘制路径曲线"
        )

    # 设置横纵坐标比例一致
    plt.axis("equal")

    # 显示网格线
    plt.grid(True)

    # 设置图像信息
    plt.title(
        "A* Grid Path Planning"
    )

    plt.xlabel("x [m]")
    plt.ylabel("y [m]")

    # 显示图例
    plt.legend()

    # 显示图像
    plt.show()

if __name__ == "__main__":
    main()













# nodes=["s","n1","n2","n3"]

# graph={
#     "s":[("n1",3),("n2",7)],
#     "n1":[("n2",3),("n3",2)],
#     "n2":[],
#     "n3":[]
# }

# g_cost={
#     "s":math.inf,
#     "n1":math.inf,
#     "n2":math.inf,
#     "n3":math.inf
# }
# parent = {
#     "s": None,
#     "n1": None,
#     "n2": None,
#     "n3": None
# }

# start_node="s"
# goal_node="n2"
# g_cost[start_node]=0

# open_list=[start_node]
# closed_list=[]

# def relax(current_node,next_node,edge_cost):
#     candidate_cost=g_cost[current_node]+edge_cost
#     if candidate_cost<g_cost[next_node]:
#         g_cost[next_node]=candidate_cost
#         parent[next_node]=current_node

# def expand_node(current_node):
#     print(f"\n正在扩展节点：{current_node}")
#     if current_node in open_list:
#         open_list.remove(current_node)
#         if current_node not in closed_list:
#             closed_list.append(current_node)

#     for next_node,edge_cost in graph[current_node]:
#         relax(current_node,next_node,edge_cost)

#         if next_node not in open_list and next_node not in closed_list:
#             open_list.append(next_node)

# def select_next_node():
#     print("\n开始从OPEN中选择下一个节点")
#     print("当前OPEN：", open_list)

#     if len(open_list)==0:
#         return None
#     best_node=open_list[0]
#     for node in open_list:
#         if g_cost[node]<g_cost[best_node]:
#             best_node=node

#     return best_node
# def reconstruct_path(goal_node):
#     print("\n开始恢复路径")
#     path=[]
#     current_node=goal_node
#     while current_node is not None:
#         path.append(current_node)
#         current_node=parent[current_node]
#     path.reverse()

#     return path

# step_count=0
# goal_found=False

# while len(open_list)>0:
#     print("\n----------------------------------------")
#     print(f"第{step_count + 1}次搜索")
#     print("----------------------------------------")

#     print("选择前的OPEN：", open_list)
#     print("选择前的CLOSED：", closed_list)
#     print("当前g值：", g_cost)
    
#     current_node = select_next_node()
#     if current_node is None:
#         break
#     step_count +=1
#     if current_node==goal_node:
#         print(f"\n找到目标节点：{goal_node}")
#         open_list.remove(current_node)

#         if current_node not in closed_list:
#             closed_list.append(current_node)
#         goal_found=True
#         break
#     expand_node(current_node)

# print("\n========== 搜索结束 ==========")
# print("总搜索步骤：", step_count)
# print("最终g值：", g_cost)
# print("最终OPEN：", open_list)
# print("最终CLOSED：", closed_list)
# if goal_found:
#     print("成功找到目标节点")
#     print("目标节点：", goal_node)
#     print("到达目标的最低成本：", g_cost[goal_node])
#     final_path = reconstruct_path(goal_node)
#     print("最低成本路径：", final_path)
# else:
#     print("没有找到目标节点")