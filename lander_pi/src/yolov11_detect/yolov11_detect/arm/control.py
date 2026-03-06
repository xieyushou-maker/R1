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
        L = self.A2 * np.sin(j2) + self.A3 * np.sin(j2 + j3) +self.A4 * np.sin(j2 + j3 + j4)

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

        # 计算high和alpha
        high = z - self.A1
        alpha = np.arcsin((len_val - (self.A2 * np.sin(self.j2) + self.A3 * np.sin(self.j2 + self.j3))) / self.A4)

        # 计算中间变量L和H
        L = len_val - self.A4 * np.sin(alpha)
        H = high - self.A4 * np.cos(alpha)

        # 计算j3
        cos_j3 = (L ** 2 + H ** 2 - self.A2 ** 2 - self.A3 ** 2) / (2 * self.A2 * self.A3)

        # 确保cos_j3在有效范围内
        if cos_j3 < -1:
            cos_j3 = -1
        elif cos_j3 > 1:
            cos_j3 = 1

        sin_j3 = np.sqrt(1 - cos_j3 ** 2)
        if not elbow_up:
            sin_j3 = -sin_j3

        self.j3 = np.arctan2(sin_j3, cos_j3)

        # 计算j2
        K1 = self.A2 + self.A3 * np.cos(self.j3)
        K2 = self.A3 * np.sin(self.j3)

        cos_j2 = (K1 * H + K2 * L) / (K1 ** 2 + K2 ** 2)

        # 确保cos_j2在有效范围内
        if cos_j2 < -1:
            cos_j2 = -1
        elif cos_j2 > 1:
            cos_j2 = 1

        sin_j2 = np.sqrt(1 - cos_j2 ** 2)
        if elbow_up:
            sin_j2 = sin_j2
        else:
            sin_j2 = -sin_j2

        self.j2 = np.arctan2(sin_j2, cos_j2)

        # 计算j4
        self.j4 = alpha - self.j2 - self.j3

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

        # 末端位置（通过正运动学计算）
        end_effector = np.array([self.x, self.y, self.z])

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
        (0.0,0.02, 0.1, "Position 1"),
        (0.08, 0.02, 0.06, "Position 2"),
        (0.1, -0.05, 0.15, "Position 3"),
    ]

    for i, (x, y, z, name) in enumerate(test_positions):
        print(f"\n{name}: Target Position (x={x:.2f}, y={y:.2f}, z={z:.2f})")

        try:
            # 计算逆运动学（肘部向上配置）
            j1, j2, j3, j4 = robot.inverse_kinematics(x, y, z, elbow_up=True)

            print(f"Joint Angles (radians):")
            print(f"  j1: {j1:.4f} rad ({np.degrees(j1):.2f}°)")
            print(f"  j2: {j2:.4f} rad ({np.degrees(j2):.2f}°)")
            print(f"  j3: {j3:.4f} rad ({np.degrees(j3):.2f}°)")
            print(f"  j4: {j4:.4f} rad ({np.degrees(j4):.2f}°)")

            # 验证正运动学
            x_check, y_check, z_check = robot.forward_kinematics(j1, j2, j3, j4)
            error = np.sqrt((x - x_check) ** 2 + (y - y_check) ** 2 + (z - z_check) ** 2)
            print(f"Forward Kinematics Check:")
            print(f"  Computed: ({x_check:.4f}, {y_check:.4f}, {z_check:.4f})")
            print(f"  Error: {error:.6f}")

            # 绘制机械臂
            fig = plt.figure(figsize=(15, 5))

            # 肘部向上配置
            ax1 = fig.add_subplot(131, projection='3d')
            robot.inverse_kinematics(x, y, z, elbow_up=True)
            robot.plot_robot(ax1)
            ax1.set_title(f'{name} - Elbow Up')

            # 肘部向下配置
            ax2 = fig.add_subplot(132, projection='3d')
            robot.inverse_kinematics(x, y, z, elbow_up=False)
            robot.plot_robot(ax2)
            ax2.set_title(f'{name} - Elbow Down')

            # 关节角度可视化
            ax3 = fig.add_subplot(133)
            joints = ['j1', 'j2', 'j3', 'j4']
            angles_up = [np.degrees(j) for j in robot.inverse_kinematics(x, y, z, elbow_up=True)]
            angles_down = [np.degrees(j) for j in robot.inverse_kinematics(x, y, z, elbow_up=False)]

            x_pos = np.arange(len(joints))
            width = 0.35

            ax3.bar(x_pos - width / 2, angles_up, width, label='Elbow Up', alpha=0.8)
            ax3.bar(x_pos + width / 2, angles_down, width, label='Elbow Down', alpha=0.8)

            ax3.set_xlabel('Joint')
            ax3.set_ylabel('Angle (degrees)')
            ax3.set_title('Joint Angles Comparison')
            ax3.set_xticks(x_pos)
            ax3.set_xticklabels(joints)
            ax3.legend()
            ax3.grid(True, alpha=0.3)

            plt.tight_layout()
            plt.show()

        except Exception as e:
            print(f"Error calculating inverse kinematics: {e}")


def interactive_demo():
    """
    交互式演示：用户输入目标位置
    """
    robot = FourDOFManipulator(A1=0.026, A2=0.074, A3=0.074, A4=0.049, p=0.08)

    print("=" * 50)
    print("Interactive 4-DOF Robot Demo")
    print("=" * 50)

    while True:
        try:
            print("\nEnter target position (or 'q' to quit):")
            x_str = input("X coordinate: ")
            if x_str.lower() == 'q':
                break

            y_str = input("Y coordinate: ")
            z_str = input("Z coordinate: ")

            x = float(x_str)
            y = float(y_str)
            z = float(z_str)

            # 计算两种配置
            configs = [("Elbow Up", True), ("Elbow Down", False)]

            fig = plt.figure(figsize=(15, 5))

            for i, (name, elbow_up) in enumerate(configs):
                try:
                    # 计算逆运动学
                    j1, j2, j3, j4 = robot.inverse_kinematics(x, y, z, elbow_up)

                    # 绘制
                    ax = fig.add_subplot(1, 2, i + 1, projection='3d')
                    robot.plot_robot(ax)
                    ax.set_title(f'Target: ({x:.2f}, {y:.2f}, {z:.2f})\n{name}')

                    print(f"\n{name}:")
                    print(f"  j1: {np.degrees(j1):.2f}°")
                    print(f"  j2: {np.degrees(j2):.2f}°")
                    print(f"  j3: {np.degrees(j3):.2f}°")
                    print(f"  j4: {np.degrees(j4):.2f}°")

                except Exception as e:
                    print(f"  Cannot reach target with {name} configuration")

            plt.tight_layout()
            plt.show()

        except ValueError:
            print("Please enter valid numbers.")
        except Exception as e:
            print(f"Error: {e}")


if __name__ == "__main__":
    # 运行测试
    test_inverse_kinematics()

    # 运行交互式演示（取消注释以使用）
    # interactive_demo()