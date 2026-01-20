"""
路侧超时停车监测系统
主要组件：
1. 车辆检测模块（YOLOv8/v11）
2. 车辆跟踪模块
3. 停车状态判断模块
4. 计时与报警模块
"""

import cv2
import numpy as np
from collections import defaultdict
import time
from datetime import datetime
import os
import logging
from dataclasses import dataclass,field
from typing import Dict, List, Tuple, Optional
import json


@dataclass
class Vehicle:
    """车辆信息类"""
    id: int
    bbox: Tuple[int, int, int, int]  # (x1, y1, x2, y2)
    parked_time: Optional[float]  # 开始停车时间戳
    last_update_time: float  # 最后更新时间
    is_parked: bool = False
    has_alerted: bool = False
    alert_time: Optional[float] = None
    track_history: list = field(default_factory=list)  # 中心点轨迹
    
class ParkingMonitor:
    def __init__(self, config_path: str = "config.json"):
        """
        初始化监控系统
        
        参数:
            config_path: 配置文件路径
        """
        # 配置日志
        logging.basicConfig(level=logging.INFO)
        # 创建日志记录器
        self.logger = logging.getLogger(__name__)
        
        # 加载配置
        self.config = self.load_config(config_path)
        
        # 停车检测参数
        self.parking_threshold = self.config.get("parking_threshold", 3.0)  # 停车判断阈值（秒）
        self.timeout_threshold = self.config.get("timeout_threshold", 180)  # 超时阈值（秒）
        self.stationary_threshold = self.config.get("stationary_threshold", 10)  # 静止阈值（像素）
        
        # 车辆跟踪相关
        self.vehicles: Dict[int, Vehicle] = {}
        self.next_vehicle_id = 0
        self.track_buffer = {}

        self.parked_count = 0       # 当前停在区域中的车辆计数
        self.timeout_count = 0      # 当前超时的车辆计数
        
        # 区域设置
        self.parking_zones = self.config.get("parking_zones", [])  # 停车区域，在此程序中当做“禁停区域”来用
        # self.no_parking_zones = self.config.get("no_parking_zones", [])  # 禁停区域
        
        # 状态跟踪
        self.frame_count = 0
        self.alert_queue = []
        
        # 创建输出目录
        self.output_dir = self.config.get("output_dir", "output")
        os.makedirs(os.path.join(self.output_dir, "alerts"), exist_ok=True)
        os.makedirs(os.path.join(self.output_dir, "snapshots"), exist_ok=True)

        # 视频输出相关
        self.video_writer = None
        self.output_video_path = None
        self.output_video_size = None
        self._warned_no_writer = False
        
    def load_config(self, config_path: str) -> dict:
        """加载配置文件"""
        default_config = {
            "parking_threshold": 3.0,        # 停车判断阈值（秒）
            "timeout_threshold": 60,         # 超时阈值（秒）
            "stationary_threshold": 10,      # 静止阈值（像素）
            "confidence_threshold": 0.5,     # 置信度阈值
            "iou_threshold": 0.5,            # IoU匹配阈值
            "output_dir": "output",          # 输出目录
            "save_snapshots": True,          # 是否保存快照
            "alert_interval": 300            # 报警间隔（秒）
        }
        
        if os.path.exists(config_path):
            with open(config_path, 'r') as f:
                user_config = json.load(f)
                default_config.update(user_config)
        
        return default_config
    
    def detect_vehicles(self, frame: np.ndarray) -> List[dict]:
        """
        使用YOLO检测车辆
        
        参数:
            frame: 输入图像
            
        返回:
            车辆检测结果列表，每个元素包含:
                bbox: 边界框 [x1, y1, x2, y2]
                confidence: 置信度
                class_id: 类别ID
        """
        # 这里应该调用YOLO模型进行检测
        # 实际实现时，使用YOLOv8/v11的推理代码
        
        # 示例返回格式
        detections = []
        
        # TODO: 替换为实际的YOLO推理代码
        # from ultralytics import YOLO
        # model = YOLO('yolo11s.pt')
        # results = model(frame)[0]
        
        
        return detections
    
    def calculate_iou(self, bbox1: Tuple, bbox2: Tuple) -> float:
        """计算两个边界框的IoU"""
        x1 = max(bbox1[0], bbox2[0])
        y1 = max(bbox1[1], bbox2[1])
        x2 = min(bbox1[2], bbox2[2])
        y2 = min(bbox1[3], bbox2[3])
        
        if x2 < x1 or y2 < y1:
            return 0.0
        
        intersection = (x2 - x1) * (y2 - y1)
        area1 = (bbox1[2] - bbox1[0]) * (bbox1[3] - bbox1[1])
        area2 = (bbox2[2] - bbox2[0]) * (bbox2[3] - bbox2[1])
        union = area1 + area2 - intersection
        
        return intersection / union if union > 0 else 0
    
    def is_in_parking_zone(self, bbox_center: Tuple[int, int]) -> bool:
        """
        判断车辆是否在停车区域内
        
        参数:
            bbox_center: 车辆边界框中心点坐标 (x, y)
            
        返回:
            bool: 是否在停车区域内
        """
        if not self.parking_zones:
            # 如果没有定义停车区域，默认整个画面都是
            return True
            
        for zone in self.parking_zones:
            # zone格式: [[x1,y1], [x2,y2], ...] 多边形顶点
            if self.point_in_polygon(bbox_center, zone):
                return True
        return False

    def is_in_no_parking_zone(self, bbox_center: Tuple[int, int]) -> bool:
        """
        判断车辆是否在飞停车区域内
        
        参数:
            bbox_center: 车辆边界框中心点坐标 (x, y)
            
        返回:
            bool: 是否在停车区域内
        """
        if not self.no_parking_zones:
            # 如果没有定义非停车区域，默认整个画面都是
            return True
            
        for zone in self.no_parking_zones:
            # zone格式: [[x1,y1], [x2,y2], ...] 多边形顶点
            if self.point_in_polygon(bbox_center, zone):
                return True
        return False

    def point_in_polygon(self, point: Tuple, polygon: List[Tuple]) -> bool:
        """判断点是否在多边形内（射线法）"""
        x, y = point
        n = len(polygon)
        inside = False
        
        p1x, p1y = polygon[0]
        for i in range(1, n + 1):
            p2x, p2y = polygon[i % n]
            if y > min(p1y, p2y):
                if y <= max(p1y, p2y):
                    if x <= max(p1x, p2x):
                        if p1y != p2y:
                            xinters = (y - p1y) * (p2x - p1x) / (p2y - p1y) + p1x
                        if p1x == p2x or x <= xinters:
                            inside = not inside
            p1x, p1y = p2x, p2y
            
        return inside
    
    def track_vehicles(self, detections: List[dict]) -> Dict[int, Vehicle]:
        """
        跟踪车辆并更新状态
        
        参数:
            detections: 当前帧的检测结果
            
        返回:
            更新后的车辆字典
        """
        current_time = time.time()
        
        # 如果没有检测到车辆，清空超过一定时间未更新的车辆
        if not detections:
            self._cleanup_old_vehicles(current_time)
            return self.vehicles
            
        # 匹配现有车辆
        matched = set()
        unmatched_detections = list(range(len(detections)))
        
        for vehicle_id, vehicle in list(self.vehicles.items()):
            best_iou = 0
            best_idx = -1
            
            for i, det in enumerate(detections):
                if i in matched:
                    continue
                    
                iou = self.calculate_iou(vehicle.bbox, det['bbox'])
                if iou > best_iou and iou > self.config.get("iou_threshold", 0.3):
                    best_iou = iou
                    best_idx = i
            
            if best_idx != -1:
                # 更新车辆位置
                det = detections[best_idx]
                vehicle.bbox = det['bbox']
                vehicle.last_update_time = current_time
                
                # 计算中心点并更新轨迹
                center_x = (det['bbox'][0] + det['bbox'][2]) // 2
                center_y = (det['bbox'][1] + det['bbox'][3]) // 2
                vehicle.track_history.append((center_x, center_y))
                
                # 保持轨迹长度不超过阈值
                if len(vehicle.track_history) > 50:
                    vehicle.track_history.pop(0)
                
                # 判断停车状态
                self._update_parking_status(vehicle_id, vehicle, current_time)
                
                matched.add(best_idx)
                unmatched_detections.remove(best_idx)
            else:
                # 车辆可能已离开
                if current_time - vehicle.last_update_time > 5.0:  # 5秒未更新认为离开
                    del self.vehicles[vehicle_id]
        
        # 添加新车辆
        for idx in unmatched_detections:
            det = detections[idx]
            if det['confidence'] < self.config.get("confidence_threshold", 0.5):
                continue
                
            center_x = (det['bbox'][0] + det['bbox'][2]) // 2
            center_y = (det['bbox'][1] + det['bbox'][3]) // 2
            
            if self.is_in_parking_zone((center_x, center_y)):
                vehicle = Vehicle(
                    id=self.next_vehicle_id,
                    bbox=det['bbox'],
                    parked_time=None,
                    last_update_time=current_time,
                    track_history=[(center_x, center_y)]
                )
                self.vehicles[self.next_vehicle_id] = vehicle
                self.next_vehicle_id += 1
        
        return self.vehicles
    
    def _update_parking_status(self, vehicle_id: int, vehicle: Vehicle, current_time: float):
        """
        更新车辆的停车状态
        
        参数:
            vehicle_id: 车辆ID
            vehicle: 车辆对象
            current_time: 当前时间戳
        """
        # 判断是否在停车区域
        center_x = (vehicle.bbox[0] + vehicle.bbox[2]) // 2
        center_y = (vehicle.bbox[1] + vehicle.bbox[3]) // 2
        
        if not self.is_in_parking_zone((center_x, center_y)):
            # 不在停车区域，重置停车状态
            if vehicle.is_parked:
                vehicle.is_parked = False
                vehicle.parked_time = None
                vehicle.has_alerted = False
                self.logger.info(f"车辆 {vehicle_id} 已离开停车区域")
            return
        
        # 判断是否静止
        if len(vehicle.track_history) >= 10:
            # 计算最近10个轨迹点的移动距离
            recent_points = vehicle.track_history[-10:]
            distances = []
            
            for i in range(1, len(recent_points)):
                x1, y1 = recent_points[i-1]
                x2, y2 = recent_points[i]
                distance = np.sqrt((x2-x1)**2 + (y2-y1)**2)
                distances.append(distance)
            
            avg_distance = np.mean(distances) if distances else 0
            
            if avg_distance < self.stationary_threshold:
                # 车辆静止
                if not vehicle.is_parked:
                    # 开始停车
                    vehicle.is_parked = True
                    vehicle.parked_time = current_time
                    self.logger.info(f"车辆 {vehicle_id} 开始停车，时间: {current_time}")
                
                # 检查是否超时
                parked_duration = current_time - vehicle.parked_time
                if parked_duration > self.timeout_threshold:
                    if not vehicle.has_alerted:
                        # 首次超时报警
                        self._trigger_alert(vehicle_id, vehicle, current_time)
                    elif (current_time - vehicle.alert_time) > self.config.get("alert_interval", 300):
                        # 重复报警（如果配置了间隔）
                        self._trigger_alert(vehicle_id, vehicle, current_time)
            else:
                # 车辆在移动，重置停车状态
                if vehicle.is_parked:
                    vehicle.is_parked = False
                    vehicle.parked_time = None
                    vehicle.has_alerted = False
                    self.logger.info(f"车辆 {vehicle_id} 已移动")
    
    def _trigger_alert(self, vehicle_id: int, vehicle: Vehicle, current_time: float):
        """
        触发超时停车报警
        
        参数:
            vehicle_id: 车辆ID
            vehicle: 车辆对象
            current_time: 当前时间戳
        """
        vehicle.has_alerted = True
        vehicle.alert_time = current_time
        
        # 生成报警信息
        alert_info = {
            "vehicle_id": vehicle_id,
            "alert_time": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            "parked_duration": current_time - vehicle.parked_time,
            "location": vehicle.bbox,
            "timestamp": current_time
        }
        
        self.alert_queue.append(alert_info)
        
        # 保存报警记录
        alert_file = os.path.join(self.output_dir, "alerts", 
                                 f"alert_{vehicle_id}_{int(current_time)}.json")
        with open(alert_file, 'w') as f:
            json.dump(alert_info, f, indent=2)
        
        self.logger.warning(f"⚠️ 车辆 {vehicle_id} 超时停车报警！已停车 {alert_info['parked_duration']:.1f} 秒")
        
        # TODO: 发送报警通知（邮件、短信、API调用等）
        # self.send_notification(alert_info)
    
    def _cleanup_old_vehicles(self, current_time: float):
        """清理长时间未更新的车辆"""
        timeout = 10.0  # 10秒未更新认为离开
        to_remove = []
        
        for vehicle_id, vehicle in self.vehicles.items():
            if current_time - vehicle.last_update_time > timeout:
                to_remove.append(vehicle_id)
        
        for vehicle_id in to_remove:
            del self.vehicles[vehicle_id]
    
    def process_frame(self, frame: np.ndarray) -> np.ndarray:
        """
        处理单帧图像
        
        参数:
            frame: 输入图像帧
            
        返回:
            绘制了结果的图像帧
        """
        self.frame_count += 1
        
        # 初始化视频写入器（第一次处理帧时）
        if self.output_video_path and self.video_writer is None:
            print("初始化视频写入器...")
            self._init_video_writer((frame.shape[1], frame.shape[0]))  # (width, height)
        

        # 车辆检测
        self.detections = self.detect_vehicles(frame)
       #print("检测结果：", self.detections)
        # 车辆跟踪与状态更新
        self.track_vehicles(self.detections)
        
        # 在图像上绘制结果
        result_frame = self.draw_results(frame)

         # 写入视频帧
        self._write_video_frame(result_frame)
        
        # 当有超时车辆时，保存快照,否则不保存（可选）
        if self.timeout_count >0:
            if self.config.get("save_snapshots", False) and self.frame_count % 60 == 0:
                # 获取当前时间戳并格式化为 YYYYMMDD_HHMMSS 格式
                timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
                snapshot_path = os.path.join(self.output_dir, "snapshots", 
                                            f"snapshot_{timestamp}.jpg")
                cv2.imwrite(snapshot_path, result_frame)
        
            
        return result_frame
    
    def draw_results(self, frame: np.ndarray) -> np.ndarray:
        """在图像上绘制检测和跟踪结果"""
        result = frame.copy()
        current_time = time.time()
        
        # 绘制停车区域（为简单起见，当做禁停区域用）
        for zone in self.parking_zones:
            pts = np.array(zone, np.int32).reshape((-1, 1, 2))
            self.draw_dashed_polyline(result, pts, True, (0, 255, 255), 2, 15, 10)  # 绿色虚线
            cv2.putText(result, "Parking Zone", (zone[0][0], zone[0][1]-10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)

        # # 绘制禁停区域
        # for zone in self.no_parking_zones:
        #     pts = np.array(zone, np.int32).reshape((-1, 1, 2))
        #     self.draw_dashed_polyline(result, pts, True, (0, 0, 255), 2, 15, 10)  # 红色虚线
        #     cv2.putText(result, "No Parking", (zone[0][0], zone[0][1]-10),
        #             cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 2)
        
        #print("已检测到的车辆信息：", self.vehicles)
        # 绘制车辆边界框和信息
        for vehicle_id, vehicle in self.vehicles.items():
            x1, y1, x2, y2 = vehicle.bbox
            
            # 根据停车状态设置颜色
            if vehicle.is_parked:
                parked_duration = current_time - vehicle.parked_time
                if parked_duration > self.timeout_threshold:
                    color = (0, 0, 255)  # 红色：超时停车
                else:
                    color = (0, 255, 255)  # 黄色：停车中
            else:
                color = (0, 255, 0)  # 绿色：行驶中
            
            # 绘制边界框
            cv2.rectangle(result, (x1, y1), (x2, y2), color, 2)
            
            # 绘制车辆ID
            cv2.putText(result, f"ID: {vehicle_id}", (x1, y1-10),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)
            
            # 如果停车，显示停车时间
            if vehicle.is_parked:
                parked_duration = current_time - vehicle.parked_time
                time_text = f"Parked: {parked_duration:.1f}s"
                cv2.putText(result, time_text, (x1, y1-30),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)
                
                if parked_duration > self.timeout_threshold:
                    cv2.putText(result, "TIMEOUT!", (x1, y1-50),
                               cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
            
            # 绘制轨迹
            if len(vehicle.track_history) > 1:
                points = np.array(vehicle.track_history, np.int32)
                cv2.polylines(result, [points], False, color, 2)

        # 绘制原始检测框（未跟踪或新检测到的）
        # 使用蓝色框显示当前帧的检测结果，并标注类别与置信度
        if hasattr(self, 'detections') and self.detections:
            for det in self.detections:
                try:
                    x1, y1, x2, y2 = det['bbox']
                    conf = det.get('confidence', 0)
                    cls_name = det.get('class_name', str(det.get('class_id', '')))
                    # 用较细的蓝色框表示原始检测
                    cv2.rectangle(result, (x1, y1), (x2, y2), (255, 0, 0), 1)
                    cv2.putText(result, f"{cls_name}:{conf:.2f}", (x1, y1-5),
                               cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 0, 0), 1)
                except Exception:
                    continue
        
        # 显示统计信息
        self.parked_count = sum(1 for v in self.vehicles.values() if v.is_parked)
        self.timeout_count = sum(1 for v in self.vehicles.values() 
                           if v.is_parked and (current_time - v.parked_time) > self.timeout_threshold)
        
        cv2.putText(result, f"timeout_threshold: {self.timeout_threshold}s", (10, 30),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
        cv2.putText(result, f"Vehicles: {len(self.detections)}", (10, 60),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
        cv2.putText(result, f"Parked: {self.parked_count}", (10, 90),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
        cv2.putText(result, f"Timeout: {self.timeout_count}", (10, 120),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
        cv2.putText(result, f"Designed by: Easyway 2025", (10, 150),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 1)
        
        # 显示报警信息
        if self.alert_queue:
            latest_alert = self.alert_queue[-1]
            alert_text = f"ALERT: Vehicle {latest_alert['vehicle_id']} timeout!"
            cv2.putText(result, alert_text, (10, result.shape[0] - 20),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
        
        return result
    
    def run_video_stream(self, video_source: str = "0"):
        """
        运行视频流处理
        
        参数:
            video_source: 视频源（摄像头索引或视频文件路径）
        """
        if video_source.isdigit():
            cap = cv2.VideoCapture(int(video_source))
        else:
            cap = cv2.VideoCapture(video_source)
        
        if not cap.isOpened():
            self.logger.error(f"无法打开视频源: {video_source}")
            return
        
        self.logger.info("开始处理视频流...")
        
        try:
            while True:
                ret, frame = cap.read()
                if not ret:
                    self.logger.warning("无法读取帧，退出...")
                    break
                
                # 处理帧
                processed_frame = self.process_frame(frame)
                
                # 显示结果（除非在无头模式下）
                if not hasattr(self, '_headless') or not self._headless:
                    cv2.imshow("Parking Monitor", processed_frame)
                
                # 按'q'退出
                if cv2.waitKey(1) & 0xFF == ord('q'):
                    break
                
                # 控制处理频率（可选）
                time.sleep(0.03)  # 大约30fps
                
        except KeyboardInterrupt:
            self.logger.info("用户中断处理")
        finally:
            cap.release()
            self._release_video_writer()  # 释放视频写入器
            cv2.destroyAllWindows()
            self.logger.info("视频处理结束")

    def draw_dashed_polyline(self, img, pts, closed, color, thickness=1, dash_length=10, gap_length=10):
            """
            绘制虚线多边形
            
            参数:
                img: 图像
                pts: 点数组 (应为 numpy array)
                closed: 是否闭合
                color: 颜色
                thickness: 线条粗细
                dash_length: 虚线段长度
                gap_length: 间隔长度
            """
            # 确保 pts 是 numpy 数组
            if isinstance(pts, list):
                pts = np.array(pts, dtype=np.int32)
            
            pts = pts.reshape(-1, 2)
            num_points = len(pts)
            
            for i in range(num_points - 1):
                self._draw_dashed_line(img, tuple(pts[i]), tuple(pts[i+1]), color, thickness, dash_length, gap_length)
            
            # 如果是闭合图形，连接最后一个点和第一个点
            if closed and num_points > 2:
                self._draw_dashed_line(img, tuple(pts[-1]), tuple(pts[0]), color, thickness, dash_length, gap_length)
    def _draw_dashed_line(self, img, start, end, color, thickness=1, dash_length=10, gap_length=10):
        """
        绘制虚线段
        """
        # 计算线段总长度和方向
        dx = end[0] - start[0]
        dy = end[1] - start[1]
        length = np.sqrt(dx*dx + dy*dy)
        
        if length == 0:
            return
        
        # 计算单位向量
        unit_dx = dx / length
        unit_dy = dy / length
        
        # 绘制虚线
        pos = 0
        while pos < length:
            # 绘制实线段
            dash_end = min(pos + dash_length, length)
            start_pt = (int(start[0] + unit_dx * pos), int(start[1] + unit_dy * pos))
            end_pt = (int(start[0] + unit_dx * dash_end), int(start[1] + unit_dy * dash_end))
            cv2.line(img, start_pt, end_pt, color, thickness)
            
            # 跳过间隔
            pos = dash_end + gap_length

    def set_output_video(self, output_path: str, fps: int = 30):
        """
        设置输出视频参数
        
        参数:
            output_path: 输出视频路径
            fps: 视频帧率
        """
        self.output_video_path = output_path
        self.output_fps = fps
        # 确保输出目录存在
        output_dir = os.path.dirname(output_path)
        if output_dir:
            os.makedirs(output_dir, exist_ok=True)

    def _init_video_writer(self, frame_size):
        """
        初始化视频写入器
        
        参数:
            frame_size: 帧尺寸 (width, height)
        """
        if self.output_video_path and self.video_writer is None:
            fourcc = cv2.VideoWriter_fourcc(*'mp4v')
            self.video_writer = cv2.VideoWriter(
                self.output_video_path, 
                fourcc, 
                self.output_fps, 
                frame_size
            )
            self.output_video_size = frame_size
            print(f"视频写入器已初始化，输出路径: {self.output_video_path}")
        else:
            print("视频输出路径未设置，或视频写入器已存在，请勿重复初始化")

    def _write_video_frame(self, frame):
        """
        写入视频帧
        
        参数:
            frame: 要写入的帧
        """
        # 如果没有设置输出路径，说明不打算保存视频，直接返回（静默）
        if not getattr(self, 'output_video_path', None):
            return

        # 如果已设置输出路径但写入器尚未初始化，则只警告一次
        if self.video_writer is None:
            if not getattr(self, '_warned_no_writer', False):
                self.logger.warning("视频写入器未初始化，无法写入帧（如果需要保存输出，请调用 set_output_video()）")
                self._warned_no_writer = True
            return

        # 写入帧（确保尺寸一致）
        if frame.shape[1] != self.output_video_size[0] or frame.shape[0] != self.output_video_size[1]:
            frame = cv2.resize(frame, self.output_video_size)
        self.video_writer.write(frame)

    def _release_video_writer(self):
        """释放视频写入器"""
        if self.video_writer is not None:
            self.video_writer.release()
            self.video_writer = None


def main():
    """主函数"""
    # 创建监控器
    monitor = ParkingMonitor("config.json")
    
    # 运行视频流处理
    # monitor.run_video_stream("0")  # 使用摄像头
    # monitor.run_video_stream("video.mp4")  # 使用视频文件
    
    # 或者处理单张图片
    # frame = cv2.imread("test_image.jpg")
    # result = monitor.process_frame(frame)
    # cv2.imshow("Result", result)
    # cv2.waitKey(0)

if __name__ == "__main__":
    main()