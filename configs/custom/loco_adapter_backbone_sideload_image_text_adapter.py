_base_ = (
    "../../third_party/mmyolo/configs/yolov8/" "yolov8_l_syncbn_fast_8xb16-500e_coco.py"
)
env_cfg = dict(find_unused_parameters=True, cudnn_benchmark=True)
custom_imports = dict(imports=["yolo_world"], allow_failed_imports=False)

# hyper-parameters
num_classes = 5
num_training_classes = 5
max_epochs = 40  # 80
close_mosaic_epochs = 20
save_epoch_intervals = 5
text_channels = 512
img_scale = (640, 640)
affine_scale = 0.8
neck_embed_channels = [128, 256, _base_.last_stage_out_channels // 2]
neck_num_heads = [4, 8, _base_.last_stage_out_channels // 2 // 32]
base_lr = 2e-4
weight_decay = 0.01
train_batch_size_per_gpu = 4
load_from = "/yolo/weights/yolo_world_v2_l_obj365v1_goldg_pretrain-a82b1fe3.pth"
# load_from = "/yolo/weights/l_stage1-7d280586.pth"
# text_model_name = "../pretrained_models/clip-vit-base-patch32-projection"
text_model_name = "openai/clip-vit-base-patch32"
persistent_workers = False
copypaste_prob = 0.3
find_unused_parameters = True

backbone_cfg = _base_.model.backbone.copy()
backbone_cfg.update(
    plugins=[
        dict(
            cfg=dict(
                type="ConvAdapter",
                scaling=0.5,
            ),
            stages=(False, False, True, False),
        ),
        dict(
            cfg=dict(
                type="ConvAdapter",
                scaling=0.5,
            ),
            stages=(False, False, False, True),
        ),
    ]
)

# model settings
model = dict(
    type="YOLOWorldDetector",
    mm_neck=True,
    num_train_classes=num_training_classes,
    num_test_classes=num_classes,
    use_peft=True,
    data_preprocessor=dict(type="YOLOWDetDataPreprocessor"),
    backbone=dict(
        _delete_=True,
        type="MultiModalYOLOBackbone",
        image_model=backbone_cfg,
        text_model=dict(
            type="HuggingCLIPLanguageBackbone",
            model_name=text_model_name,
            frozen_modules=["all"],
            adapter_inject_layers=4,
            adapter_dim=128,
            use_text_adapter=True,
        ),
        with_text_model=True,
    ),
    neck=dict(
        type="YOLOWorldPAFPN",
        # type="YOLOWorldDualPAFPN",
        guide_channels=text_channels,
        embed_channels=neck_embed_channels,
        num_heads=neck_num_heads,
        block_cfg=dict(type="MaxSigmoidCSPLayerWithTwoConv"),
    ),
    bbox_head=dict(
        type="YOLOWorldHead",
        head_module=dict(
            type="YOLOWorldHeadModule",
            use_bn_head=True,
            embed_dims=text_channels,
            num_classes=num_training_classes,
            reg_max=16,
        ),
    ),
    train_cfg=dict(assigner=dict(num_classes=num_training_classes)),
)

# dataset settings
text_transform = [
    dict(
        type="RandomLoadText",
        num_neg_samples=(num_classes // 2, num_classes),
        max_num_samples=num_training_classes,
        padding_to_max=True,
        padding_value="",
    ),
    dict(
        type="mmdet.PackDetInputs",
        meta_keys=(
            "img_id",
            "img_path",
            "ori_shape",
            "img_shape",
            "scale_factor",
            "flip",
            "flip_direction",
            "pad_param",
            "texts",
        ),
    ),
]

mosaic_affine_transform = [
    dict(
        type="MultiModalMosaic",
        img_scale=img_scale,
        pad_val=114.0,
        pre_transform=_base_.pre_transform,
    ),
    dict(type="YOLOv5CopyPaste", prob=copypaste_prob),
    dict(
        type="YOLOv5RandomAffine",
        max_rotate_degree=0.0,
        max_shear_degree=0.0,
        # min_bbox_size=1,
        max_aspect_ratio=100.0,
        scaling_ratio_range=(1 - affine_scale, 1 + affine_scale),
        # img_scale is (width, height)
        border=(-img_scale[0] // 2, -img_scale[1] // 2),
        border_val=(114, 114, 114),
    ),
]

train_pipeline = [
    *_base_.pre_transform,
    *mosaic_affine_transform,
    dict(
        type="YOLOv5MultiModalMixUp",
        prob=_base_.mixup_prob,
        pre_transform=[*_base_.pre_transform, *mosaic_affine_transform],
    ),
    *_base_.last_transform[:-1],
    *text_transform,
]
train_pipeline_stage2 = [*_base_.train_pipeline_stage2[:-1], *text_transform]

coco_train_dataset = dict(
    _delete_=True,
    type="MultiModalDataset",
    dataset=dict(
        type="YOLOv5CocoDataset",
        data_root="/yolo/data/LOCO",
        ann_file="annotations/train.json",
        metainfo=dict(
            classes=[
                "small_load_carrier",
                "forklift",
                "pallet",
                "stillage",
                "pallet_truck",
            ]
        ),
        data_prefix=dict(img="train/"),
        filter_cfg=dict(filter_empty_gt=False, min_size=32),
    ),
    class_text_path="/yolo/data/texts/loco_class_texts.json",
    pipeline=train_pipeline,
)

train_dataloader = dict(
    persistent_workers=persistent_workers,
    batch_size=train_batch_size_per_gpu,
    collate_fn=dict(type="yolow_collate"),
    dataset=coco_train_dataset,
)
test_pipeline = [
    *_base_.test_pipeline[:-1],
    dict(type="LoadText"),
    dict(
        type="mmdet.PackDetInputs",
        meta_keys=(
            "img_id",
            "img_path",
            "ori_shape",
            "img_shape",
            "scale_factor",
            "pad_param",
            "texts",
        ),
    ),
]
coco_val_dataset = dict(
    _delete_=True,
    type="MultiModalDataset",
    dataset=dict(
        type="YOLOv5CocoDataset",
        data_root="/yolo/data/LOCO",
        ann_file="annotations/val.json",
        data_prefix=dict(img="val/"),
        metainfo=dict(
            classes=[
                "small_load_carrier",
                "forklift",
                "pallet",
                "stillage",
                "pallet_truck",
            ]
        ),
        filter_cfg=dict(filter_empty_gt=False, min_size=32),
    ),
    class_text_path="/yolo/data/texts/loco_class_texts.json",
    pipeline=test_pipeline,
)
val_dataloader = dict(dataset=coco_val_dataset)
test_dataloader = val_dataloader
# training settings
default_hooks = dict(
    param_scheduler=dict(
        type="YOLOv5ParamSchedulerHook",
        scheduler_type="linear",
        # scheduler_type="cosine",
        lr_factor=0.01,
        max_epochs=max_epochs,
    ),
    checkpoint=dict(max_keep_ckpts=-1, save_best=None, interval=save_epoch_intervals),
    logger=dict(type="LoggerHook", interval=10),
)
custom_hooks = [
    dict(
        type="EMAHook",
        ema_type="ExpMomentumEMA",
        momentum=0.0001,
        update_buffers=True,
        strict_load=False,
        priority=49,
    ),
    dict(
        type="mmdet.PipelineSwitchHook",
        switch_epoch=max_epochs - close_mosaic_epochs,
        switch_pipeline=train_pipeline_stage2,
    ),
    dict(
        type="mmengine.hooks.EarlyStoppingHook",
        monitor="coco/bbox_mAP_50",  # coco/bbox_mAP or 'loss'
        rule="greater",
        patience=8,
        min_delta=0.001,
    ),
]
train_cfg = dict(
    max_epochs=max_epochs,
    val_interval=5,
    dynamic_intervals=[
        ((max_epochs - close_mosaic_epochs), _base_.val_interval_stage2)
    ],
)

optim_wrapper = dict(
    optimizer=dict(
        _delete_=True,
        type="AdamW",
        lr=base_lr,
        weight_decay=weight_decay,
        batch_size_per_gpu=train_batch_size_per_gpu,
    ),
    paramwise_cfg=dict(
        norm_decay_mult=0.0,
        bias_decay_mult=0.0,
        custom_keys={
            "backbone": dict(lr_mult=0.0),
            # "neck": dict(lr_mult=0.0),
            "bbox_head": dict(lr_mult=1.0),
            "backbone.image_model.stage3.2": dict(lr_mult=1.0),
            "backbone.image_model.stage3.3": dict(lr_mult=1.0),
            "backbone.image_model.stage4.3": dict(lr_mult=1.0),
            "backbone.image_model.stage4.4": dict(lr_mult=1.0),
            "backbone.text_model.model.text_model.encoder.layers.8.adapter": dict(
                lr_mult=1.0
            ),
            "backbone.text_model.model.text_model.encoder.layers.9.adapter": dict(
                lr_mult=1.0
            ),
            "backbone.text_model.model.text_model.encoder.layers.10.adapter": dict(
                lr_mult=1.0
            ),
            "backbone.text_model.model.text_model.encoder.layers.11.adapter": dict(
                lr_mult=1.0
            ),
        },
    ),
    constructor="YOLOWv5OptimizerConstructor",
)

# evaluation settings
val_evaluator = dict(
    _delete_=True,
    type="mmdet.CocoMetric",
    proposal_nums=(100, 1, 10),
    ann_file="/yolo/data/LOCO/annotations/val.json",
    metric="bbox",
    # format_only=False,
    classwise=True,
)
