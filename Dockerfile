FROM docker.io/nvidia/cuda:11.8.0-devel-ubuntu22.04

ENV FORCE_CUDA="1" \
    MMCV_WITH_OPS=1 \
    DEBIAN_FRONTEND=noninteractive \
    PYTHONUNBUFFERED=1

# Basic packages
RUN apt update && apt install locales
RUN locale-gen en_US en_US.UTF-8 && update-locale LC_ALL=en_US.UTF-8 LANG=en_US.UTF-8
ENV LANG=en_US.UTF-8
RUN apt-get install -y --no-install-recommends \
    python3-pip python3-dev python3-wheel \
    libgl1-mesa-glx libsm6 libxext6 libxrender-dev libglib2.0-0 \
    git software-properties-common curl

# ROS2 packages
RUN add-apt-repository universe && apt update
ENV ROS_APT_SOURCE_VERSION=1.1.0
RUN curl -L -o /tmp/ros2-apt-source.deb "https://github.com/ros-infrastructure/ros-apt-source/releases/download/${ROS_APT_SOURCE_VERSION}/ros2-apt-source_${ROS_APT_SOURCE_VERSION}.$(. /etc/os-release && echo $VERSION_CODENAME)_all.deb"
RUN dpkg -i /tmp/ros2-apt-source.deb
RUN apt update && apt upgrade -y  && apt install -y ros-humble-ros-base ros-dev-tools \
    && rm -rf /var/lib/apt/lists/* \
    && apt clean

# Python dependencies
RUN pip3 install --upgrade pip wheel \
    && pip config set global.index-url https://pypi.org/simple \
    && pip3 install torch==2.1.2+cu118 torchvision==0.16.2+cu118 torchaudio==2.1.2+cu118 --index-url https://download.pytorch.org/whl/cu118 \
    && pip3 install --no-cache-dir \
    gradio==5.6.0 \
    opencv-python==4.9.0.80 \
    supervision \
    mmengine==0.10.4 \
    setuptools \
    openmim \
    onnx \
    onnxsim \
    git+https://github.com/lvis-dataset/lvis-api \
    numpy==1.23.5 \
    fastapi \
    uvicorn \
    pillow

# MM packages
RUN mim install mmcv==2.1.0 \
    && mim install mmengine==0.10.6 \
    && mim install mmdet==3.3.0 \
    && mim install mmyolo==0.6.0

COPY . /yolo
WORKDIR /yolo

# Package dependencies
RUN pip install "safetensors<0.4.0" && pip3 install -e ./third_party/mmyolo \
    && pip3 install -e .
