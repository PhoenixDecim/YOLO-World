# YOLO-World ROS2 Wrapper

ROS 2 wrapper for YOLO-World open-vocabulary detection. Subscribes to a camera image topic and publishes detections as `vision_msgs/Detection2DArray`. Optional annotated image output.

## Dependencies

- ROS 2 (Humble and above recommended)
- Python libraries: `torch`, `mmengine`, `mmdet`, `opencv-python`, `numpy`, `cv_bridge`, `vision_msgs`, optional `supervision`
- YOLO-World config & checkpoint files

## Setup
- Run the following commands to build the package
```bash
colcon build --symlink-install
source install/setup.bash
```

## Run
- Use the launch script to start the ros2 node
```bash
ros2 launch yolo_world_ros2 yolo_world.launch.py
```

## Video Publisher
- Use the following command to start the video publisher node
```bash
ros2 run yolo_world_ros2 video_publisher.py <video_file>
```