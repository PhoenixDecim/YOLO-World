# Copyright (c) Tencent Inc. All rights reserved.
import os
import cv2
import time
import json
import torch
import argparse
import numpy as np
import os.path as osp
from mmengine.config import Config, DictAction
from mmengine.runner.amp import autocast
from mmengine.dataset import Compose
from mmengine.utils import ProgressBar
from mmdet.apis import init_detector
from mmdet.utils import get_test_pipeline_cfg
import supervision as sv


# Annotator setup
class LabelAnnotator(sv.LabelAnnotator):
    @staticmethod
    def resolve_text_background_xyxy(center_coordinates, text_wh, position):
        center_x, center_y = center_coordinates
        text_w, text_h = text_wh
        return center_x, center_y, center_x + text_w, center_y + text_h


BOUNDING_BOX_ANNOTATOR = sv.RoundBoxAnnotator(thickness=1, roundness=0.01)
MASK_ANNOTATOR = sv.MaskAnnotator()
LABEL_ANNOTATOR = LabelAnnotator(text_padding=4, text_scale=0.5, text_thickness=1)

images_dict = {}
annotations_dict = {}


def parse_args():
    parser = argparse.ArgumentParser(description="YOLO-World Optimized Demo")
    parser.add_argument("config", help="test config file path")
    parser.add_argument("checkpoint", help="checkpoint file")
    parser.add_argument("image", help="image path or directory")
    parser.add_argument("text", help="class labels (comma-separated or txt file)")
    parser.add_argument("--topk", default=100, type=int, help="keep topk predictions")
    parser.add_argument(
        "--threshold", default=0.3, type=float, help="confidence threshold"
    )
    parser.add_argument("--device", default="cuda:0", help="device for inference")
    parser.add_argument("--show", action="store_true", help="display results")
    parser.add_argument(
        "--annotation", action="store_true", help="save annotations as COCO"
    )
    parser.add_argument(
        "--reparam",
        type=bool,
        default=False,
        help="If the text embeddings are already reparametrized",
    )
    parser.add_argument("--amp", action="store_true", help="use AMP for inference")
    parser.add_argument(
        "--output-dir", default="demo_outputs", help="directory for output"
    )
    parser.add_argument(
        "--cfg-options", nargs="+", action=DictAction, help="override config options"
    )
    return parser.parse_args()


def run_inference_on_images(
    model,
    images,
    texts,
    test_pipeline,
    output_dir,
    topk=100,
    threshold=0.3,
    use_amp=False,
    show=False,
    annotation=False,
    reparam=False,
):
    if not osp.exists(output_dir):
        os.makedirs(output_dir)

    model.eval()
    if not reparam:
        model.reparameterize(texts)

    total_time = 0.0
    progress_bar = ProgressBar(len(images))

    for image_path in images:
        start = time.time()

        torch.cuda.empty_cache()

        data_info = dict(img_id=0, img_path=image_path, texts=texts)
        data_info = test_pipeline(data_info)
        data_batch = {
            "inputs": data_info["inputs"].unsqueeze(0),
            "data_samples": [data_info["data_samples"]],
        }

        with autocast(enabled=use_amp), torch.no_grad():
            output = model.test_step(data_batch)[0]
            pred_instances = output.pred_instances
            pred_instances = pred_instances[pred_instances.scores > threshold]

        if len(pred_instances.scores) > topk:
            indices = pred_instances.scores.topk(topk).indices
            pred_instances = pred_instances[indices]

        pred_instances = pred_instances.cpu()

        bboxes = pred_instances.bboxes.numpy()
        scores = pred_instances.scores.numpy()
        labels = pred_instances.labels.numpy()
        masks = pred_instances.get("masks", None)
        masks = masks.numpy() if masks is not None else None

        detections = sv.Detections(
            xyxy=bboxes,
            class_id=labels,
            confidence=scores,
            mask=masks,
        )

        image = cv2.imread(image_path)
        label_list = [
            f"{texts[cid][0]} {conf:.2f}"
            for cid, conf in zip(detections.class_id, detections.confidence)
        ]

        annotated = BOUNDING_BOX_ANNOTATOR.annotate(image.copy(), detections)
        annotated = LABEL_ANNOTATOR.annotate(annotated, detections, labels=label_list)
        if masks is not None:
            annotated = MASK_ANNOTATOR.annotate(annotated, detections)

        cv2.imwrite(osp.join(output_dir, osp.basename(image_path)), annotated)

        if annotation:
            images_dict[osp.basename(image_path)] = image
            annotations_dict[osp.basename(image_path)] = detections

        if show:
            cv2.imshow("Image", annotated)
            if cv2.waitKey(0) == 27:
                cv2.destroyAllWindows()

        elapsed = time.time() - start
        print(f"Inference time for {osp.basename(image_path)}: {elapsed:.4f}s")
        total_time += elapsed
        progress_bar.update()

    if annotation:
        sv.DetectionDataset(
            classes=texts, images=images_dict, annotations=annotations_dict
        ).as_coco(annotations_path=os.path.join(output_dir, "yolo_annotations.json"))

    print(f"\nProcessed {len(images)} images.")
    print(f"Average inference time: {total_time / len(images):.4f}s")


if __name__ == "__main__":
    args = parse_args()

    cfg = Config.fromfile(args.config)
    if args.cfg_options:
        cfg.merge_from_dict(args.cfg_options)

    cfg.work_dir = osp.join("./work_dirs", osp.splitext(osp.basename(args.config))[0])
    model = init_detector(cfg, checkpoint=args.checkpoint, device=args.device)

    test_pipeline_cfg = get_test_pipeline_cfg(cfg=cfg)
    test_pipeline = Compose(test_pipeline_cfg)

    if args.text.endswith(".txt"):
        with open(args.text) as f:
            texts = [[line.strip()] for line in f.readlines()] + [[" "]]
    else:
        texts = [[label.strip()] for label in args.text.split(",")] + [[" "]]

    if osp.isfile(args.image):
        image_paths = [args.image]
    else:
        image_paths = [
            osp.join(args.image, fname)
            for fname in os.listdir(args.image)
            if fname.lower().endswith((".jpg", ".png", ".jpeg"))
        ]

    run_inference_on_images(
        model=model,
        images=image_paths,
        texts=texts,
        test_pipeline=test_pipeline,
        output_dir=args.output_dir,
        topk=args.topk,
        threshold=args.threshold,
        use_amp=args.amp,
        show=args.show,
        annotation=args.annotation,
        reparam=args.reparam,
    )
