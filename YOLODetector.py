import numpy as np
from typing import List
import logging


class YOLODetector:
    """YOLO检测器封装类"""
    
    def __init__(self, model_path: str = "yolo11s.pt", device: str = "cuda"):
        """
        初始化YOLO检测器
        
        参数:
            model_path: 模型文件路径
            device: 运行设备 ('cuda' 或 'cpu')
        """
        # 配置日志
        logging.basicConfig(level=logging.INFO)
        # 创建日志记录器
        self.logger = logging.getLogger(__name__)
        
        try:
            from ultralytics import YOLO
            self.model = YOLO(model_path)
            self.device = device
            self.class_names = self.model.names
        except ImportError:
            self.logger.error("请安装ultralytics: pip install ultralytics")
            raise
    
    def detect(self, frame: np.ndarray) -> List[dict]:
        """
        检测图像中的车辆
        
        参数:
            frame: 输入图像
            
        返回:
            检测结果列表
        """
        # 仅检测车辆类别（根据YOLO的类别ID）
        # 通常车辆类别ID：car=2, truck=7, bus=5等
        vehicle_classes = [2, 5, 7]  # 可根据实际模型调整
        
        #print("正在使用YOLODetector 的 detect 进行车辆检测...")

        results = self.model(frame, classes=vehicle_classes, device=self.device, verbose=False)
        #results = self.model(frame,classes=vehicle_classes, device=self.device)   # 显示测试信息
        
        detections = []
        for result in results:
            boxes = result.boxes
            if boxes is not None:
                for box in boxes:
                    # 获取边界框坐标
                    x1, y1, x2, y2 = box.xyxy[0].cpu().numpy()
                    confidence = box.conf[0].cpu().numpy()
                    class_id = int(box.cls[0].cpu().numpy())
                    
                    detections.append({
                        'bbox': (int(x1), int(y1), int(x2), int(y2)),
                        'confidence': float(confidence),
                        'class_id': class_id,
                        'class_name': self.class_names[class_id]
                    })
        
        return detections