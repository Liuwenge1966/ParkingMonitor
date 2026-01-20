#!/usr/bin/env python3
"""
部署脚本：启动路侧超时停车监测系统
"""

import argparse
import sys
import logging

# 配置日志
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


from ParkingMonitor import ParkingMonitor
from YOLODetector import YOLODetector

def parse_arguments():
    parser = argparse.ArgumentParser(description="路侧超时停车监测系统")
    parser.add_argument("--source", type=str, default=r"E:\用于模型训练与测试的原图及视频\公路匝道车流.webm",
                       help="视频源 (摄像头索引或视频文件路径)")
    parser.add_argument("--config", type=str, default="config.json",
                       help="配置文件路径")
    parser.add_argument("--model", type=str, default="yolo11s.pt",
                       help="YOLO模型路径")
    parser.add_argument("--save-output", action="store_true",
                       help="保存输出视频")
    parser.add_argument("--output-video", type=str, default=r"E:\用于模型训练与测试的原图及视频\公路匝道车流-output.mp4",
                       help="输出视频路径")
    parser.add_argument("--headless", action="store_true",
                       help="无头模式（不显示GUI）")
    return parser.parse_args()

def main():
    args = parse_arguments()
    
    # 创建并配置监控器
    monitor = ParkingMonitor(args.config)
    
    # 设置YOLO检测器
    try:
        detector = YOLODetector(args.model)
        # 将detector集成到monitor中
        monitor.detect_vehicles = detector.detect
    except Exception as e:
        logger.error(f"加载YOLO模型失败: {e}")
        sys.exit(1)
    
    # 运行监控
    if args.save_output:
        print(f"设置保存输出视频location: {args.output_video}...")
        monitor.set_output_video(args.output_video)
    
    monitor.run_video_stream(args.source)

if __name__ == "__main__":
    main()