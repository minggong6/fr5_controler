import threading
import time
import numpy as np
import cv2
import open3d as o3d
import pygame
from fr5_camera import GeminiCamera, DualGeminiCamera
from fr5_robot import FR5Robot

# 轨迹插值函数
def interpolate_trajectory(start_pose, end_pose, steps):
    """
    在两个位姿之间进行线性插值，生成中间点。
    
    参数:
        start_pose: 起始位姿 [x, y, z, rx, ry, rz]
        end_pose: 结束位姿 [x, y, z, rx, ry, rz]
        steps: 插值点数量（生成的点数，不包含起始点，包含结束点）
        
    返回:
        interpolated_poses: 插值后的位姿列表 [[x, y, z, rx, ry, rz], ...]
    """
    start_arr = np.array(start_pose)
    end_arr = np.array(end_pose)
    
    interpolated_poses = []
    # linspace 生成从0到1的系数，去掉第一个0（即起始点），保留最后一个1（即结束点）
    # 这样可以保证连续执行时不会重复发送起始点
    ratios = np.linspace(0, 1, steps + 1)[1:]
    
    for r in ratios:
        # 简单的线性插值
        # 注意：对于欧拉角，小范围运动线性插值是可以接受的，大幅度旋转建议用四元数插值(Slerp)
        pose = start_arr + (end_arr - start_arr) * r
        interpolated_poses.append(pose.tolist())
        
    return interpolated_poses

# 摄像头处理函数
def camera_thread():
    # 创建双相机对象
    try:
        camera = DualGeminiCamera()
        print("双相机模式已启动")
    except Exception as e:
        print(f"双相机启动失败: {e}，尝试回退到单相机模式...")
        camera = GeminiCamera() # 回退到单相机

    # 创建窗口
    win_flag = cv2.WINDOW_NORMAL | cv2.WINDOW_KEEPRATIO | cv2.WINDOW_GUI_EXPANDED
    cv2.namedWindow("Dual Cameras", flags=win_flag)

    while True:
        # 判断是单相机还是双相机
        if hasattr(camera, 'get_images'):
             img1_rgb, img2_rgb = camera.get_images()
             
             # 处理图像显示
             show_img = None
             
             # 转换为 BGR 用于显示
             img1_bgr = cv2.cvtColor(img1_rgb, cv2.COLOR_RGB2BGR) if img1_rgb is not None else None
             img2_bgr = cv2.cvtColor(img2_rgb, cv2.COLOR_RGB2BGR) if img2_rgb is not None else None

             if img1_bgr is not None and img2_bgr is not None:
                 # 拼接
                 if img1_bgr.shape != img2_bgr.shape:
                      img2_bgr = cv2.resize(img2_bgr, (img1_bgr.shape[1], img1_bgr.shape[0]))
                 show_img = np.hstack((img1_bgr, img2_bgr))
             elif img1_bgr is not None:
                 show_img = img1_bgr
             elif img2_bgr is not None:
                 show_img = img2_bgr
             else:
                 # 无图像，显示黑屏
                 show_img = np.zeros((480, 640, 3), dtype=np.uint8)
        else:
            # 单相机逻辑兼容
            img_rgb = camera.get_image()
            show_img = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2BGR)

        # 显示图像
        cv2.imshow("Dual Cameras", show_img)
        key = cv2.waitKey(1)
        if key == ord('q'):
            # 如果按键为q 代表quit 退出程序
            break

    # 关闭摄像头
    if hasattr(camera, 'release'):
        camera.release()
        
    # 销毁所有的窗口
    cv2.destroyAllWindows()

# 机械臂处理函数
def robot_arm_thread():
    error_codes = {
        -7: ("上传文件不存在", "检查文件名称是否正确"),
        -6: ("保存文件路径不存在", "检查文件路径是否正确"),
        -5: ("LUA文件不存在", "检查lua文件名称是否正确"),
        -4: ("xmlrpc接口执行失败", "请联系后台工程"),
        -3: ("xmlrpc通讯失败", "请检查网络连接及服务器IP地址是否正确"),
        -2: ("与控制器通讯异常", "检查与控制器硬件连接"),
        -1: ("其他错误", "联系售后工程师查看控制器日志"),
        0: ("调用成功", ""),
        1: ("接口参数个数不一致", "检查接口参数个数"),
        3: ("接口参数值异常", "检查参数类型或范围"),
        8: ("轨迹文件打开失败", "检查TPD轨迹文件是否存在或轨迹名是否正确"),
        9: ("TPD文件名发送失败", "检查TPD轨迹名是否正确"),
        10: ("TPD文件内容发送失败", "检查TPD文件内容是否正确")
    }

    # 初始化机器人
    fr5 = FR5Robot(ip='192.168.58.2')
    robot = fr5.rpc
    pygame.init()
    pygame.joystick.init()
    if pygame.joystick.get_count() == 0:
        print("没有检测到手柄，请连接手柄再试。")
        return
    joystick = pygame.joystick.Joystick(0)
    joystick.init()

    # 移动步长/速度设置
    # 分轴设置速度，解决关节1超速问题
    # 关节1通常负责带动机器人左右摆动（配合Y轴运动），如果Y轴速度过快或离基座太近，关节1容易超速
    # 进一步降低速度以确保稳定，避免错误码14
    max_speed_x = 30.0    # 前后移动速度
    max_speed_y = 15.0    # 左右移动速度 (大幅下调，防止J1超速)
    max_speed_z = 30.0    # 上下移动速度
    
    max_speed_rx = 5.0    # 俯仰旋转速度 (降低)
    max_speed_rz = 5.0    # 自转速度 (降低)
    
    dt = 0.08
    # 夹爪初始化
    # 由于FR5Robot类初始化时会自动复位并激活夹爪，这里只需配置即可
    robot.SetGripperConfig(4, 0, 0, 1)
    time.sleep(0.5)
    # robot.ActGripper(1, 1) # FR5Robot init already does this
    time.sleep(2)

    gripper_open = True
    gripper_position = 100  # 初始夹爪开合度，范围 [0, 100]
    gripper_speed = 100  # 夹爪开合速度
    gripper_force = 50  # 夹爪的力
    gripper_step = 50  # 每次按键的步长调整量
    debounce_time = 0.3  # 去抖动时间，300毫秒

    # 初始化 flag
    motion_enabled = True
    stop_button_prev = 0

    try:
        while True:
            pygame.event.pump()

            # 读取手柄输入
            
            # 定义按键映射 (根据用户反馈修正)
            # Button 4 -> LB
            # Button 5 -> RB
            # Button 3 -> X 
            # 推测 Button 2 -> Y (避免 X=3 与原 Y=3 冲突，通常 X/Y 互为 Neighbor)
            # 推测 Button 0 -> A, Button 1 -> B
            BTN_A = 0
            BTN_B = 1
            BTN_X = 3  # 用户指定
            BTN_Y = 2  # 推测修改，原为3
            BTN_LB = 4 # User define
            BTN_RB = 5 # User define

            # 功能分配：
            # X 键 (BTN_X) -> 暂停/继续 
            # RB 键 (BTN_RB) -> 夹爪打开
            # LB 键 (BTN_LB) -> 夹爪关闭
            
            stop_button = joystick.get_button(BTN_X) 
            if stop_button and not stop_button_prev:
                motion_enabled = not motion_enabled
                print(f"运动状态切换: {'运行' if motion_enabled else '暂停'}")
            stop_button_prev = stop_button
            
            left_x = joystick.get_axis(0)
            left_y = joystick.get_axis(1)
            right_x = joystick.get_axis(3)
            right_y = joystick.get_axis(4)
            # 获取十字键(hat)输入
            hat_x, hat_y = joystick.get_hat(0)
            # LT是button 6, RT是button 7
            rt_val = 1.0 if joystick.get_button(7) else 0.0
            lt_val = 1.0 if joystick.get_button(6) else 0.0

            # 获取当前位姿
            current_pose = robot.GetActualTCPPose()
            ret_code, pose = current_pose

            if ret_code == 0 and isinstance(pose, list) and len(pose) == 6:
                x, y, z, rx, ry, rz = pose
            else:
                print("返回值不是预期的6个元素，实际为:", current_pose)
                continue
            
            # 如果处于暂停状态，强制所有速度为0
            if not motion_enabled:
                velocity_x = 0
                velocity_y = 0
                velocity_z = 0
                angular_velocity_rx = 0
                angular_velocity_ry = 0
                angular_velocity_rz = 0
            else:
                # 计算移动速度
                # left_x 取反以修正左右方向控制相反的问题
                # 使用分轴速度限制
                velocity_x = -max_speed_x * left_x + max_speed_x * hat_x
                velocity_y = max_speed_y * left_y - max_speed_y * hat_y
                velocity_z = max_speed_z * (rt_val - lt_val)
                angular_velocity_rz = max_speed_rz * right_x
                angular_velocity_rx = max_speed_rx * right_y

            # 计算新的目标位置和姿态
            # 预测 dt 时间后的目标位置
            target_x = x + velocity_x * dt
            target_y = y + velocity_y * dt
            target_z = z + velocity_z * dt
            target_rx = rx + angular_velocity_rx * dt
            target_rz = rz + angular_velocity_rz * dt
            
            # 当前位姿和目标位姿
            current_p = [x, y, z, rx, ry, rz]
            target_p = [target_x, target_y, target_z, target_rx, ry, target_rz]

            pos_gain = [1.0] * 6
            
            # "疯狂插值"回归：手动指定插值步数
            # 注意：dt=0.05s。如果 steps=25，则指令周期=2ms (500Hz)。
            # 如果 steps 太大(比如100)，指令周期会小于 1ms，可能会导致通讯堵塞或控制器计算出的速度异常(超速报警)。
            # 建议范围：10 (5ms/200Hz) 到 25 (2ms/500Hz)
            # 降低到20，使单步时间为4ms (250Hz)，减轻控制器压力
            interpolation_steps = 25  
            sub_dt = dt / interpolation_steps
            
            # 生成插值轨迹
            path_points = interpolate_trajectory(current_p, target_p, interpolation_steps)
            
            # 执行微步轨迹
            for point in path_points:
                # cmdT 建议设置为指令周期，这里匹配 sub_dt
                ret = robot.ServoCart(0, point, pos_gain, cmdT=sub_dt)
                if ret != 0:
                    error_description, solution = error_codes.get(ret, ("未知错误", "请查看日志"))
                    print(f"伺服更新失败，错误码：{ret}，错误描述：{error_description}，处理建议：{solution}")
                    break
                # 控制发送频率
                time.sleep(sub_dt)

            # 夹爪控制
            
            button_rb = joystick.get_button(BTN_RB) # 夹爪打开
            button_lb = joystick.get_button(BTN_LB) # 夹爪关闭
            
            button_a = joystick.get_button(BTN_A)
            button_b = joystick.get_button(BTN_B)

            # 使用 RB 键控制夹爪打开
            if button_rb:
                gripper_position = min(gripper_position + gripper_step, 100)  # 限制最大值为 100
                robot.MoveGripper(1, gripper_position, gripper_speed, gripper_force, 30000, 1, 0, 0, 0, 0)
                print(f"夹爪打开到: {gripper_position}")
                time.sleep(debounce_time)  # 去抖动延迟

            # 使用 LB 键控制夹爪关闭
            if button_lb:
                gripper_position = max(gripper_position - gripper_step, 0)  # 限制最小值为 0
                robot.MoveGripper(1, gripper_position, gripper_speed, gripper_force, 30000, 1, 0, 0, 0, 0)
                print(f"夹爪关闭到: {gripper_position}")
                time.sleep(debounce_time)  # 去抖动延迟

            # 夹爪旋转控制
            if button_a:
                print("夹爪左旋")
                angular_velocity_j6 = max_speed_rx # 使用RX速度作为参考
                current_joint_pos = robot.GetActualJointPosDegree()[1]
                new_j6 = current_joint_pos[5] + angular_velocity_j6 * dt
                # 补充缺失参数 axisPos=[0.0, 0.0] 和 cmdT=dt
                robot.ServoJ([current_joint_pos[0], current_joint_pos[1], current_joint_pos[2], 
                             current_joint_pos[3], current_joint_pos[4], new_j6], [0.0, 0.0], cmdT=dt)
                # 旋转时也需要一点延时控制频率，防止发送过快
                time.sleep(dt)

            elif button_b:
                print("夹爪右旋")
                angular_velocity_j6 = -max_speed_rx
                current_joint_pos = robot.GetActualJointPosDegree()[1]
                new_j6 = current_joint_pos[5] + angular_velocity_j6 * dt
                # 补充缺失参数 axisPos=[0.0, 0.0] 和 cmdT=dt
                robot.ServoJ([current_joint_pos[0], current_joint_pos[1], current_joint_pos[2], 
                             current_joint_pos[3], current_joint_pos[4], new_j6], [0.0, 0.0], cmdT=dt)
                # 旋转时也需要一点延时控制频率，防止发送过快
                time.sleep(dt)

            # time.sleep(dt) # 已经在插值循环中延时了，这里不需要再延时

    except KeyboardInterrupt:
        print("控制结束。")

    finally:
        # robot.ServoMoveEnd()
        pygame.quit()

# 启动线程
camera_thread = threading.Thread(target=camera_thread)
robot_arm_thread = threading.Thread(target=robot_arm_thread)

camera_thread.start()
robot_arm_thread.start()

camera_thread.join()
robot_arm_thread.join()
