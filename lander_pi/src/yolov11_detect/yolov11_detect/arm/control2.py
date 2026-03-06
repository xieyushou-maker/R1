import numpy as np
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D


class FourDOFManipulator:
    def __init__(self, A1=0.026, A2=0.074, A3=0.074, A4=0.049, p=0.08):
        """
        初始化4自由度机械臂参数
        A1, A2, A3, A4: 各连杆长度
        p: 末端偏移量
        """
        self.A1 = A1
        self.A2 = A2
        self.A3 = A3
        self.A4 = A4
        self.p = p

        # 关节角度（弧度）
        self.j1 = 0.0
        self.j2 = 0.0
        self.j3 = 0.0
        self.j4 = 0.0

        # 末端位置
        self.x = 0.0
        self.y = 0.0
        self.z = 0.0

    def forward_kinematics(self, j1, j2, j3, j4):
        """
        正运动学：根据关节角度计算末端位置
        """
        # 计算各关节位置
        L = self.A2 * np.sin(j2) + self.A3 * np.sin(j2 + j3) + self.A4 * np.sin(j2 + j3 + j4)

        x = L * np.cos(j1)
        y = L * np.sin(j1) - self.p
        z = self.A1 + self.A2 * np.cos(j2) + self.A3 * np.cos(j2 + j3) + self.A4 * np.cos(j2 + j3 + j4)

        return x, y, z

    def inverse_kinematics(self, x, y, z, elbow_up=True):
        """
        逆运动学：根据末端位置计算关节角度
        elbow_up: True表示肘部向上，False表示肘部向下
        """
        # 计算len和j1
        len_val = np.sqrt((y + self.p) ** 2 + x ** 2)
        self.j1 = np.arctan2(y + self.p, x)

        # 计算high（z方向高度减去基座高度）
        high = z - self.A1

        # 问题所在：alpha无法直接计算，需要迭代求解
        # 我们可以通过几何关系建立方程
        # 已知：len_val = A2*sin(j2) + A3*sin(j2+j3) + A4*sin(alpha)
        #      high = A2*cos(j2) + A3*cos(j2+j3) + A4*cos(alpha)
        # 其中 alpha = j2 + j3 + j4

        # 方法：先求解j2和j3（忽略A4的影响），然后调整alpha
        # 设：L_no_A4 = len_val, H_no_A4 = high
        # 我们需要找到alpha使得存在j2,j3解

        best_error = float('inf')
        best_solution = None

        # 遍历可能的alpha值
        for alpha in np.linspace(-np.pi, np.pi, 200):
            # 减去A4的影响
            L = len_val - self.A4 * np.sin(alpha)
            H = high - self.A4 * np.cos(alpha)

            # 计算j3
            numerator = L ** 2 + H ** 2 - self.A2 ** 2 - self.A3 ** 2
            denominator = 2 * self.A2 * self.A3

            if denominator == 0:
                continue

            cos_j3 = numerator / denominator

            # 检查cos_j3是否在有效范围内
            if abs(cos_j3) <= 1:
                # 有两种可能的j3解
                sin_j3_pos = np.sqrt(1 - cos_j3 ** 2)
                sin_j3_neg = -sin_j3_pos

                for sin_j3 in [sin_j3_pos, sin_j3_neg]:
                    j3 = np.arctan2(sin_j3, cos_j3)

                    # 计算j2
                    K1 = self.A2 + self.A3 * np.cos(j3)
                    K2 = self.A3 * np.sin(j3)

                    denom = K1 ** 2 + K2 ** 2
                    if denom == 0:
                        continue

                    cos_j2 = (K1 * H + K2 * L) / denom

                    # 检查cos_j2是否在有效范围内
                    if abs(cos_j2) <= 1:
                        # 有两种可能的j2解
                        sin_j2_pos = np.sqrt(1 - cos_j2 ** 2)
                        sin_j2_neg = -sin_j2_pos

                        for sin_j2 in [sin_j2_pos, sin_j2_neg]:
                            j2 = np.arctan2(sin_j2, cos_j2)

                            # 计算j4
                            j4 = alpha - j2 - j3

                            # 验证解
                            x_check, y_check, z_check = self.forward_kinematics(self.j1, j2, j3, j4)
                            error = np.sqrt((x - x_check) ** 2 + (y - y_check) ** 2 + (z - z_check) ** 2)

                            # 检查是否是肘部向上/向下的配置
                            is_elbow_up = j3 >= 0

                            if error < best_error and is_elbow_up == elbow_up:
                                best_error = error
                                best_solution = (j2, j3, j4, error)

        if best_solution is None:
            raise ValueError(f"Cannot find inverse kinematics solution for position ({x}, {y}, {z})")

        self.j2, self.j3, self.j4, error = best_solution

        # 更新末端位置
        self.x, self.y, self.z = x, y, z

        return self.j1, self.j2, self.j3, self.j4

    def get_joint_positions(self):
        """
        获取各关节在3D空间中的位置
        """
        # 基座位置
        base = np.array([0, 0, 0])

        # 关节1位置
        joint1 = np.array([0, 0, self.A1])

        # 关节2位置
        joint2 = np.array([
            self.A2 * np.sin(self.j2) * np.cos(self.j1),
            self.A2 * np.sin(self.j2) * np.sin(self.j1),
            self.A1 + self.A2 * np.cos(self.j2)
        ])

        # 关节3位置
        joint3 = np.array([
            (self.A2 * np.sin(self.j2) + self.A3 * np.sin(self.j2 + self.j3)) * np.cos(self.j1),
            (self.A2 * np.sin(self.j2) + self.A3 * np.sin(self.j2 + self.j3)) * np.sin(self.j1),
            self.A1 + self.A2 * np.cos(self.j2) + self.A3 * np.cos(self.j2 + self.j3)
        ])

        # 末端位置
        x, y, z = self.forward_kinematics(self.j1, self.j2, self.j3, self.j4)
        end_effector = np.array([x, y, z])

        return [base, joint1, joint2, joint3, end_effector]

    def plot_robot(self, ax=None):
        """
        绘制机械臂
        """
        if ax is None:
            fig = plt.figure(figsize=(10, 8))
            ax = fig.add_subplot(111, projection='3d')

        # 获取关节位置
        joints = self.get_joint_positions()
        joints = np.array(joints)

        # 绘制连杆
        ax.plot(joints[:, 0], joints[:, 1], joints[:, 2], 'o-', linewidth=3, markersize=8, color='blue')

        # 绘制基座
        ax.scatter([0], [0], [0], color='red', s=100, label='Base')

        # 绘制末端执行器
        ax.scatter([self.x], [self.y], [self.z], color='green', s=100, label='End Effector')

        # 设置坐标轴
        ax.set_xlabel('X')
        ax.set_ylabel('Y')
        ax.set_zlabel('Z')

        # 设置坐标轴范围
        max_reach = self.A1 + self.A2 + self.A3 + self.A4
        ax.set_xlim([-max_reach, max_reach])
        ax.set_ylim([-max_reach, max_reach])
        ax.set_zlim([0, max_reach])

        ax.set_title('4-DOF Robot Manipulator')
        ax.legend()
        ax.grid(True)

        return ax


def test_inverse_kinematics():
    """
    测试逆运动学
    """
    # 创建机械臂实例
    robot = FourDOFManipulator(A1=0.026, A2=0.074, A3=0.074, A4=0.049, p=0.08)

    print("=" * 50)
    print("4-DOF Robot Manipulator Inverse Kinematics Demo")
    print("=" * 50)

    # 测试多个目标位置
    test_positions = [
        (0.0, 0.1, 0.1, "Position 1"),
        (0.08, 0.02, 0.06, "Position 2"),
        (0.1, -0.05, 0.15, "Position 3"),
        (0.05, 0.05, 0.12, "Position 4"),
        (0.12, 0.0, 0.08, "Position 5"),
    ]

    for i, (x, y, z, name) in enumerate(test_positions):
        print(f"\n{name}: Target Position (x={x:.3f}, y={y:.3f}, z={z:.3f})")

        try:
            # 计算逆运动学（肘部向上配置）
            j1, j2, j3, j4 = robot.inverse_kinematics(x, y, z, elbow_up=True)

            print(f"Joint Angles:")
            print(f"  j1: {j1:.4f} rad ({np.degrees(j1):.2f}°)")
            print(f"  j2: {j2:.4f} rad ({np.degrees(j2):.2f}°)")
            print(f"  j3: {j3:.4f} rad ({np.degrees(j3):.2f}°)")
            print(f"  j4: {j4:.4f} rad ({np.degrees(j4):.2f}°)")

            # 验证正运动学
            x_check, y_check, z_check = robot.forward_kinematics(j1, j2, j3, j4)
            error = np.sqrt((x - x_check) ** 2 + (y - y_check) ** 2 + (z - z_check) ** 2)
            print(f"Forward Kinematics Check:")
            print(f"  Computed: ({x_check:.6f}, {y_check:.6f}, {z_check:.6f})")
            print(f"  Error: {error:.6f}")

            # 绘制机械臂
            fig = plt.figure(figsize=(12, 5))

            # 肘部向上配置
            ax1 = fig.add_subplot(121, projection='3d')
            robot.inverse_kinematics(x, y, z, elbow_up=True)
            robot.plot_robot(ax1)
            ax1.set_title(f'{name} - Elbow Up\nError: {error:.6f}')

            # 肘部向下配置
            ax2 = fig.add_subplot(122, projection='3d')
            try:
                robot.inverse_kinematics(x, y, z, elbow_up=False)
                robot.plot_robot(ax2)
                ax2.set_title(f'{name} - Elbow Down')
            except:
                ax2.text(0.5, 0.5, "No solution\nfor elbow down",
                         horizontalalignment='center',
                         verticalalignment='center',
                         transform=ax2.transAxes)
                ax2.set_title(f'{name} - Elbow Down (No Solution)')

            plt.tight_layout()
            plt.show()

        except Exception as e:
            print(f"Error calculating inverse kinematics: {e}")


def calculate_workspace():
    """
    计算机械臂工作空间
    """
    robot = FourDOFManipulator(A1=0.026, A2=0.074, A3=0.074, A4=0.049, p=0.08)

    # 生成随机点测试可达性
    n_points = 1000
    reachable_points = []
    unreachable_points = []

    # 生成随机目标点
    for i in range(n_points):
        # 在工作空间内随机生成点
        x = np.random.uniform(-0.15, 0.15)
        y = np.random.uniform(-0.15, 0.15)
        z = np.random.uniform(0.02, 0.18)  # 避免太接近基座

        try:
            robot.inverse_kinematics(x, y, z, elbow_up=True)
            reachable_points.append((x, y, z))
        except:
            unreachable_points.append((x, y, z))

    # 绘制工作空间
    fig = plt.figure(figsize=(12, 5))

    # 3D视图
    ax1 = fig.add_subplot(121, projection='3d')
    if reachable_points:
        reachable = np.array(reachable_points)
        ax1.scatter(reachable[:, 0], reachable[:, 1], reachable[:, 2],
                    c='green', alpha=0.5, s=10, label='Reachable')
    if unreachable_points:
        unreachable = np.array(unreachable_points)
        ax1.scatter(unreachable[:, 0], unreachable[:, 1], unreachable[:, 2],
                    c='red', alpha=0.3, s=10, label='Unreachable')

    ax1.set_xlabel('X')
    ax1.set_ylabel('Y')
    ax1.set_zlabel('Z')
    ax1.set_title('Robot Workspace')
    ax1.legend()

    # 2D投影视图
    ax2 = fig.add_subplot(122)
    if reachable_points:
        reachable = np.array(reachable_points)
        ax2.scatter(reachable[:, 0], reachable[:, 1], c='green', alpha=0.5, s=10)
    if unreachable_points:
        unreachable = np.array(unreachable_points)
        ax2.scatter(unreachable[:, 0], unreachable[:, 1], c='red', alpha=0.3, s=10)

    ax2.set_xlabel('X')
    ax2.set_ylabel('Y')
    ax2.set_title('XY Projection of Workspace')
    ax2.grid(True)
    ax2.axis('equal')

    print(f"\nWorkspace Analysis:")
    print(f"  Total points tested: {n_points}")
    print(f"  Reachable points: {len(reachable_points)} ({len(reachable_points) / n_points * 100:.1f}%)")
    print(f"  Unreachable points: {len(unreachable_points)} ({len(unreachable_points) / n_points * 100:.1f}%)")

    plt.tight_layout()
    plt.show()


if __name__ == "__main__":
    # 运行测试
    test_inverse_kinematics()

    # 计算工作空间（可选）
    # calculate_workspace()
