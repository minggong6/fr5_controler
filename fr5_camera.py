import sys
import os
import time
import numpy as np
import cv2

# Add current dir to sys.path
current_dir = os.path.dirname(os.path.abspath(__file__))
if current_dir not in sys.path:
    sys.path.append(current_dir)

# Use provided utils for connection and path setup
from orbbecsdk_utils import add_path_pyorbbecsdk, color_frame_to_bgr_img
add_path_pyorbbecsdk()
from pyorbbecsdk import *

class GeminiCamera:
    def __init__(self, name='gemini_wrist', serial_num=None, width=640, height=480):
        self.name = name
        self.serial_num = serial_num
        self.width = width
        self.height = height
        self.pipeline = None
        self.device = None
        
        self._init_camera()

    def _init_camera(self):
        print(f"[{self.name}] 正在连接奥比中光 Gemini 相机 (序列号: {self.serial_num})...")
        
        # 使用 Device List 连接特定序列号，而不是 connect_device 辅助函数
        # 这样可以支持多相机同时连接
        ctx = Context()
        device_list = ctx.query_devices()
        
        if self.serial_num is None:
             # 如果没有指定序列号，尝试获取第一个设备（单相机兼容）
             if device_list.get_count() > 0:
                 self.device = device_list.get_device_by_index(0)
             else:
                 raise RuntimeError(f"无法连接到相机: {self.name} (未检测到设备)")
        else:
             try:
                 self.device = device_list.get_device_by_serial_number(self.serial_num)
             except OBError:
                 raise RuntimeError(f"无法连接到相机: {self.name} (序列号: {self.serial_num} 未找到)")

        self.pipeline = Pipeline(self.device)
        config = Config()

        # Configure Color Stream
        try:
            profile_list = self.pipeline.get_stream_profile_list(OBSensorType.COLOR_SENSOR)
            # Try to find matching profile
            # MJPG is usually preferred for USB bandwidth
            color_profile = profile_list.get_video_stream_profile(self.width, self.height, OBFormat.MJPG, 30)
            config.enable_stream(color_profile)
        except OBError as e:
            print(f"[{self.name}] 配置配置文件时出错: {e}")
            # Fallback (Auto)
            # config.enable_stream(profile_list.get_video_stream_profile(1280, 720, OBFormat.MJPG, 30))
            raise e

        # 如果不需要可以通过跳过深度流来节省带宽 (ACT 主要使用 RGB)
        # 如果以后需要，取消注释:
        # depth_profile_list = self.pipeline.get_stream_profile_list(OBSensorType.DEPTH_SENSOR)
        # depth_profile = depth_profile_list.get_video_stream_profile(self.width, self.height, OBFormat.Y16, 30)
        # config.enable_stream(depth_profile)
        
        self.pipeline.start(config)
        print(f"[{self.name}] 管道已启动. {self.width}x{self.height}")

    def get_image(self):
        """
        返回 RGB 图像 (H, W, 3) np.uint8
        """
        # 最多等待 100ms
        frames = self.pipeline.wait_for_frames(1000)
        if frames is None:
            print(f"[{self.name}] 警告: 未接收到帧!")
            # 失败是返回黑色图像？还是重试？
            return np.zeros((self.height, self.width, 3), dtype=np.uint8)

        color_frame = frames.get_color_frame()
        if color_frame is None:
            return np.zeros((self.height, self.width, 3), dtype=np.uint8)

        # Helper returns BGR
        bgr_image = color_frame_to_bgr_img(color_frame)
        
        if bgr_image is None:
             return np.zeros((self.height, self.width, 3), dtype=np.uint8)

        # Resize if necessary (though we requested specific size)
        if bgr_image.shape[0] != self.height or bgr_image.shape[1] != self.width:
             bgr_image = cv2.resize(bgr_image, (self.width, self.height))

        # Convert to RGB for ACT
        rgb_image = cv2.cvtColor(bgr_image, cv2.COLOR_BGR2RGB)
        return rgb_image

    def close(self):
        if self.pipeline:
            self.pipeline.stop()
        if self.device:
            # self.device.close() # PyOrbbecSDK might not need explicit close if obj deleted
            pass

class DualGeminiCamera:
    """
    双目 Gemini 相机驱动类
    自动连接前两个检测到的奥比中光设备
    """
    def __init__(self, width=640, height=480):
        self.width = width
        self.height = height
        self.ctx = Context()
        self.device_list = self.ctx.query_devices()
        self.count = self.device_list.get_count()
        
        if self.count < 2:
            print(f"[DualGemini] 警告: 仅检测到 {self.count} 个设备，需要至少 2 个!")
            # 可以在这里抛出异常，或者允许降级运行(需要额外逻辑)
            # raise RuntimeError("Need at least 2 cameras")
            
        self.dev_1 = None
        self.dev_2 = None
        self.pipe_1 = None
        self.pipe_2 = None
        
        if self.count > 0:
            self.dev_1 = self.device_list.get_device_by_index(0)
            self.pipe_1 = Pipeline(self.dev_1)
            self._init_pipeline(self.pipe_1, "Cam1")
            
        if self.count > 1:
            self.dev_2 = self.device_list.get_device_by_index(1)
            self.pipe_2 = Pipeline(self.dev_2)
            self._init_pipeline(self.pipe_2, "Cam2")

    def _init_pipeline(self, pipe, name):
        config = Config()
        try:
            profile_list = pipe.get_stream_profile_list(OBSensorType.COLOR_SENSOR)
            # 尝试使用 RGB 格式以降低解码延迟 (前提是 USB 带宽足够)
            try:
                color_profile = profile_list.get_video_stream_profile(self.width, self.height, OBFormat.RGB, 30)
                config.enable_stream(color_profile)
                print(f"[{name}] 配置为 RGB {self.width}x{self.height} @ 30fps")
            except OBError:
                # 回退到 MJPG
                print(f"[{name}] RGB 配置失败，回退到 MJPG...")
                color_profile = profile_list.get_video_stream_profile(self.width, self.height, OBFormat.MJPG, 30)
                config.enable_stream(color_profile)
                
            pipe.start(config)
        except OBError as e:
            print(f"[{name}] 管道启动失败: {e}")

    def get_images(self):
        """
        返回 (img_1_rgb, img_2_rgb)
        如果某个相机未连接或无数据，对应位置返回 None
        """
        # 超时时间不宜过长，以免阻塞控制循环
        timeout_ms = 100 
        img_1 = self._get_frame_from_pipe(self.pipe_1, timeout_ms)
        img_2 = self._get_frame_from_pipe(self.pipe_2, timeout_ms)
        return img_1, img_2

    def _get_frame_from_pipe(self, pipe, timeout_ms):
        if pipe is None:
            return None
        
        frames = pipe.wait_for_frames(timeout_ms)
        if frames is None:
            return None
            
        color_frame = frames.get_color_frame()
        if color_frame is None:
            return None
            
        # 转换逻辑
        # color_frame_to_bgr_img 返回的是 BGR
        # 如果格式是 RGB，转换函数内部会切为 BGR
        # 我们为了统一习惯（Gym环境），这里统一转成 RGB 返回
        # 但要注意 color_frame_to_bgr_img 的实现
        
        # 尝试使用工具函数
        bgr_img = color_frame_to_bgr_img(color_frame)
        if bgr_img is None:
             # 手动处理
             data = np.asanyarray(color_frame.get_data())
             # 假设是 RGB
             if color_frame.get_format() == OBFormat.RGB:
                  # data is HxWx3
                  rgb_img = data.reshape((self.height, self.width, 3))
                  return rgb_img
             else:
                  return None
        
        # BGR -> RGB
        rgb_img = cv2.cvtColor(bgr_img, cv2.COLOR_BGR2RGB)
        return rgb_img

    def release(self):
        if self.pipe_1:
            try:
                self.pipe_1.stop()
            except:
                pass
        if self.pipe_2:
            try:
                self.pipe_2.stop()
            except:
                pass
