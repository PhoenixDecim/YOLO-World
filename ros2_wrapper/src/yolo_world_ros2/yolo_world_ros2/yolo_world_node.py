"""ROS 2 wrapper"""

import os
import time
import json
import numpy as np
import rclpy
import mmcv
from rclpy.node import Node
from rclpy.qos import QoSProfile, ReliabilityPolicy, HistoryPolicy
import torch
from mmengine.config import Config
from mmengine.dataset import Compose
from mmdet.apis import init_detector
from mmdet.utils import get_test_pipeline_cfg
from mmengine.runner.amp import autocast

from sensor_msgs.msg import Image
from std_msgs.msg import Header
from vision_msgs.msg import (
    Detection2DArray,
    Detection2D,
    BoundingBox2D,
    ObjectHypothesisWithPose,
)
import supervision as sv
from cv_bridge import CvBridge
import cv2


try:
    _HAS_SUPERVISION = True

    class LabelAnnotator(sv.LabelAnnotator):
        """Label Annotator class extension"""

        @staticmethod
        def resolve_text_background_xyxy(center_coordinates, text_wh, position):
            """Convert xywh to xyxy format for text

            Args:
                center_coordinates
                text_wh
                position

            Returns:
                tuple:
            """
            cx, cy = center_coordinates
            tw, th = text_wh
            return cx, cy, cx + tw, cy + th

    BOUNDING_BOX_ANNOTATOR = sv.RoundBoxAnnotator(thickness=1, roundness=0.01)
    MASK_ANNOTATOR = sv.MaskAnnotator()
    LABEL_ANNOTATOR = LabelAnnotator(text_padding=4, text_scale=0.5, text_thickness=1)
except Exception:
    _HAS_SUPERVISION = False


def _build_ndarray_pipeline(cfg: Config):
    """Clone test pipeline"""
    test_pipeline_cfg = get_test_pipeline_cfg(cfg=cfg)
    if len(test_pipeline_cfg) > 0:
        test_pipeline_cfg[0].type = "mmdet.LoadImageFromNDArray"
    return Compose(test_pipeline_cfg)


def _parse_labels(labels_param: str):
    """comma-separated labels or a .txt file."""
    if labels_param.endswith(".txt") and os.path.isfile(labels_param):
        with open(labels_param, "r") as f:
            labels = [[ln.strip()] for ln in f.readlines() if ln.strip()] + [[" "]]
    else:
        labels = [[x.strip()] for x in labels_param.split(",") if x.strip()] + [[" "]]
    return labels


class YOLOWorldNode(Node):
    """YOLOWorldNode class"""

    def __init__(self):
        super().__init__("yolo_world_node")
        self.declare_parameter("config", "")
        self.declare_parameter("checkpoint", "")
        self.declare_parameter("labels", "person,car,bicycle")
        self.declare_parameter("device", "cuda:0")
        self.declare_parameter("threshold", 0.3)
        self.declare_parameter("topk", 100)
        self.declare_parameter("amp", False)
        self.declare_parameter("reparam", False)
        self.declare_parameter("subscribe_topic", "/image_raw")
        self.declare_parameter("publish_topic", "/detections")
        self.declare_parameter("publish_overlay", False)
        self.declare_parameter("overlay_topic", "/image_annotated")
        cfg_path = self.get_parameter("config").get_parameter_value().string_value
        ckpt_path = self.get_parameter("checkpoint").get_parameter_value().string_value
        labels_param = self.get_parameter("labels").get_parameter_value().string_value
        self.device = self.get_parameter("device").get_parameter_value().string_value
        self.threshold = float(self.get_parameter("threshold").value)
        self.topk = int(self.get_parameter("topk").value)
        self.use_amp = bool(self.get_parameter("amp").value)
        self.reparam = bool(self.get_parameter("reparam").value)
        self.subscribe_topic = self.get_parameter("subscribe_topic").value
        self.publish_topic = self.get_parameter("publish_topic").value
        self.publish_overlay = bool(self.get_parameter("publish_overlay").value)
        self.overlay_topic = self.get_parameter("overlay_topic").value
        if not cfg_path or not ckpt_path:
            raise RuntimeError('Parameters "config" and "checkpoint" must be provided.')
        # Load the model weights
        self.get_logger().info("Loading model...")
        self.cfg = Config.fromfile(cfg_path)
        self.cfg.work_dir = os.path.join(
            "./work_dirs", os.path.splitext(os.path.basename(cfg_path))[0]
        )
        self.model = init_detector(self.cfg, checkpoint=ckpt_path, device=self.device)
        self.test_pipeline = _build_ndarray_pipeline(self.cfg)
        # Parse the prompt labels and reparametrize them
        self.texts = _parse_labels(labels_param)
        if not self.reparam:
            self.model.reparameterize(self.texts)
        qos = QoSProfile(
            reliability=ReliabilityPolicy.BEST_EFFORT,
            history=HistoryPolicy.KEEP_LAST,
            depth=1,
        )
        self.bridge = CvBridge()
        self.sub = self.create_subscription(
            Image, self.subscribe_topic, self.image_cb, qos
        )
        self.pub_det = self.create_publisher(Detection2DArray, self.publish_topic, 10)
        if self.publish_overlay:
            self.pub_img = self.create_publisher(Image, self.overlay_topic, 10)
        else:
            self.pub_img = None
        self.get_logger().info("yolo_world_node initialized")

    @torch.inference_mode()
    def image_cb(self, msg: Image):
        """Image callback for the image subscriber

        Args:
            msg (Image)
        """
        try:
            cv_img = self.bridge.imgmsg_to_cv2(msg, desired_encoding="bgr8")
        except Exception as e:
            self.get_logger().error(f"cv_bridge error: {e}")
            return
        start = time.time()
        data_info = dict(img_id=0, img=cv_img, texts=self.texts)
        data_info = self.test_pipeline(data_info)
        data_batch = {
            "inputs": data_info["inputs"].unsqueeze(0),
            "data_samples": [data_info["data_samples"]],
        }
        with autocast(enabled=self.use_amp):
            output = self.model.test_step(data_batch)[0]
            pred = output.pred_instances
            pred = pred[pred.scores > self.threshold]
        if len(pred.scores) > self.topk:
            top_idx = pred.scores.topk(self.topk).indices
            pred = pred[top_idx]
        pred = pred.cpu()
        bboxes = (
            pred.bboxes.numpy()
            if pred.bboxes.numel() > 0
            else np.zeros((0, 4), dtype=np.float32)
        )
        scores = (
            pred.scores.numpy()
            if pred.scores.numel() > 0
            else np.zeros((0,), dtype=np.float32)
        )
        labels = (
            pred.labels.numpy()
            if pred.labels.numel() > 0
            else np.zeros((0,), dtype=np.int64)
        )
        # Publish detection bboxes
        det_array = Detection2DArray()
        det_array.header = Header()
        det_array.header.stamp = msg.header.stamp
        det_array.header.frame_id = "front_camera_optical_frame"
        for (x1, y1, x2, y2), score, cid in zip(bboxes, scores, labels):
            det = Detection2D()
            det.header = det_array.header
            w = float(x2 - x1)
            h = float(y2 - y1)
            cx = float(x1 + w / 2.0)
            cy = float(y1 + h / 2.0)
            det.bbox = BoundingBox2D()
            det.bbox.center.position.x = cx
            det.bbox.center.position.y = cy
            det.bbox.center.theta = 0.0
            det.bbox.size_x = w
            det.bbox.size_y = h
            hyp = ObjectHypothesisWithPose()
            hyp.hypothesis.class_id = str(int(cid))
            label_text = (
                self.texts[int(cid)][0] if int(cid) < len(self.texts) else str(int(cid))
            )
            hyp.hypothesis.class_id = label_text
            hyp.hypothesis.score = float(score)
            det.results.append(hyp)
            det_array.detections.append(det)
        self.pub_det.publish(det_array)
        # Image overlay publisher
        if self.pub_img:
            try:
                overlay = cv_img.copy()
                if _HAS_SUPERVISION and bboxes.shape[0] > 0:
                    detections = sv.Detections(
                        xyxy=bboxes, class_id=labels, confidence=scores
                    )
                    label_list = [
                        f"{self.texts[cid][0]} {conf:.2f}"
                        for cid, conf in zip(detections.class_id, detections.confidence)
                    ]
                    overlay = BOUNDING_BOX_ANNOTATOR.annotate(overlay, detections)
                    overlay = LABEL_ANNOTATOR.annotate(
                        overlay, detections, labels=label_list
                    )
                else:
                    for (x1, y1, x2, y2), score, cid in zip(bboxes, scores, labels):
                        cv2.rectangle(
                            overlay,
                            (int(x1), int(y1)),
                            (int(x2), int(y2)),
                            (0, 255, 0),
                            2,
                        )
                        txt = f"{self.texts[int(cid)][0]} {score:.2f}"
                        cv2.putText(
                            overlay,
                            txt,
                            (int(x1), max(0, int(y1) - 5)),
                            cv2.FONT_HERSHEY_SIMPLEX,
                            0.5,
                            (0, 255, 0),
                            1,
                            cv2.LINE_AA,
                        )
                img_msg = self.bridge.cv2_to_imgmsg(overlay, encoding="bgr8")
                img_msg.header = det_array.header
                self.pub_img.publish(img_msg)
            except Exception as e:
                self.get_logger().warn(f"Overlay failed: {e}")
        elapsed = time.time() - start
        self.get_logger().debug(
            f"Inference {elapsed:.3f} s, N={len(det_array.detections)}"
        )


def main(args=None):
    rclpy.init(args=args)
    node = YOLOWorldNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()
