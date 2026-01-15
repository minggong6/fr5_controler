import pygame
import time

def main():
    pygame.init()
    pygame.joystick.init()

    if pygame.joystick.get_count() == 0:
        print("未检测到手柄，请检查连接！")
        return

    # 获取第一个手柄
    joystick = pygame.joystick.Joystick(0)
    joystick.init()
    
    print(f"已连接手柄: {joystick.get_name()}")
    print(f"轴数量 (Axes): {joystick.get_numaxes()}")
    print(f"按键数量 (Buttons): {joystick.get_numbuttons()}")
    print("="*30)
    print("请操作手柄查看对应的编号...")
    print("按 Ctrl+C 退出")

    try:
        while True:
            pygame.event.pump()
            
            # 打印有动作的轴 (过滤掉微小的抖动)
            for i in range(joystick.get_numaxes()):
                axis_val = joystick.get_axis(i)
                if abs(axis_val) > 0.1: # 阈值
                    print(f"轴 (Axis) {i}: {axis_val:.2f}")

            # 打印被按下的按键
            for i in range(joystick.get_numbuttons()):
                if joystick.get_button(i):
                    print(f"按键 (Button) {i} 被按下")
            
            # 打印方向键 (Hat)
            for i in range(joystick.get_numhats()):
                hat_val = joystick.get_hat(i)
                if hat_val != (0, 0):
                    print(f"方向键 (Hat) {i}: {hat_val}")

            time.sleep(0.1)

    except KeyboardInterrupt:
        print("\n测试结束")
        pygame.quit()

if __name__ == "__main__":
    main()
