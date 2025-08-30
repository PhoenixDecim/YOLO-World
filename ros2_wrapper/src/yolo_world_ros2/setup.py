from setuptools import setup

package_name = "yolo_world_ros2"

setup(
    name=package_name,
    version="0.1.0",
    packages=[package_name],
    data_files=[
        ("share/ament_index/resource_index/packages", ["resource/" + package_name]),
        ("share/" + package_name, ["package.xml"]),
        ("share/" + package_name + "/launch", ["launch/yolo_world.launch.py"]),
        ("share/" + package_name + "/config", ["config/params.yaml"]),
    ],
    scripts=[
        "test/video_publisher.py",
    ],
    install_requires=["setuptools"],
    zip_safe=True,
    maintainer="Phoenix Decim",
    maintainer_email="adarshsivanandan11@gmail.com",
    description="ROS 2 wrapper for YOLO-World open-vocabulary detection.",
    license="Apache-2.0",
    entry_points={
        "console_scripts": [
            "yolo_world_node = yolo_world_ros2.yolo_world_node:main",
            "video_publisher = test.video_publisher:main",
        ],
    },
)
