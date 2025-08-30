#!/usr/bin/env python3

import cv2
import rclpy
from rclpy.node import Node
from sensor_msgs.msg import Image
from std_msgs.msg import Header
from cv_bridge import CvBridge
import sys


class VideoPublisher(Node):
    def __init__(self, video_path, topic="/image_raw", fps=30.0):
        super().__init__("video_publisher")
        self.cap = cv2.VideoCapture(video_path)
        if not self.cap.isOpened():
            raise RuntimeError(f"Cannot open video {video_path}")
        self.publisher_ = self.create_publisher(Image, topic, 10)
        self.bridge = CvBridge()
        print(self.cap.get(cv2.CAP_PROP_FPS),fps)
        self.fps = self.cap.get(cv2.CAP_PROP_FPS) or fps
        self.timer = self.create_timer(1.0 / self.fps, self.timer_callback)

    def timer_callback(self):
        ret, frame = self.cap.read()
        if not ret:
            self.get_logger().info("End of video reached.")
            rclpy.shutdown()
            return
        msg = self.bridge.cv2_to_imgmsg(frame, encoding="bgr8")
        msg.header = Header()
        msg.header.stamp = self.get_clock().now().to_msg()
        msg.header.frame_id = "camera"
        self.publisher_.publish(msg)


def main():
    rclpy.init()
    if len(sys.argv) < 2:
        print("Usage: ros2 run yolo_world_ros2 video_publisher.py <video.mp4>")
        return
    video_path = sys.argv[1]
    node = VideoPublisher(video_path)
    rclpy.spin(node)
    node.destroy_node()
    rclpy.shutdown()


if __name__ == "__main__":
    main()
