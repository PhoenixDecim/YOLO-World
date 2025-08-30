from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node
import os

def generate_launch_description():
    return LaunchDescription([
        DeclareLaunchArgument(
            'params_file',
            default_value=os.path.join(
                os.path.dirname(__file__),
                '..',
                'config',
                'params.yaml'
            ),
            description='ROS2 parameters file'
        ),
        Node(
            package='yolo_world_ros2',
            executable='yolo_world_node',
            name='yolo_world_node',
            output='screen',
            parameters=[LaunchConfiguration('params_file')],
        )
    ])
