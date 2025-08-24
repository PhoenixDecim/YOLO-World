# Copyright (c) Tencent Inc. All rights reserved.
from typing import List, Tuple, Union
import torch
import torch.nn as nn
import numpy as np
from torch import Tensor
import torch.nn.functional as F
from mmdet.structures import OptSampleList, SampleList
from mmyolo.models.detectors import YOLODetector
from mmyolo.registry import MODELS


class ConvAdapter(nn.Module):
    def __init__(self, channels, factor=2.0):
        super().__init__()
        hidden = max(1, int(channels * factor))
        self.adapter = nn.Sequential(
            nn.Conv2d(channels, hidden, kernel_size=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(hidden, channels, kernel_size=1),
        )

    def forward(self, x):
        return self.adapter(x) + x


class MLPAdapter(nn.Module):
    def __init__(self, dim: int, factor: float = 2.0):
        super().__init__()
        hidden = max(1, int(dim * factor))
        self.adapter = nn.Sequential(
            nn.Linear(dim, hidden),
            nn.ReLU(inplace=True),
            nn.Linear(hidden, dim),
        )

    def forward(self, x):
        return self.adapter(x) + x


@MODELS.register_module()
class YOLOWorldDetector(YOLODetector):
    """Implementation of YOLOW Series"""

    def __init__(
        self,
        *args,
        mm_neck: bool = False,
        num_train_classes=80,
        num_test_classes=80,
        prompt_dim=512,
        use_peft=False,
        use_image_adapter=False,
        use_text_adapter=False,
        adapter_factor=2.0,
        **kwargs,
    ) -> None:
        self.use_image_adapter = use_image_adapter
        self.use_text_adapter = use_text_adapter
        self.mm_neck = mm_neck
        self.num_train_classes = num_train_classes
        self.num_test_classes = num_test_classes
        super().__init__(*args, **kwargs)
        if self.use_image_adapter:
            self.image_adapters = nn.ModuleList(
                [ConvAdapter(c, adapter_factor) for c in [256, 512, 512]]
            )

        if self.use_text_adapter:
            self.text_adapter = MLPAdapter(prompt_dim, adapter_factor)

        if use_peft:
            self.set_trainable_modules_peft()

    def set_trainable_modules_peft(self):
        """Freeze the existing layers and unfreeze the adapters"""
        # Freeze backbone, neck and head
        for param in self.backbone.parameters():
            param.requires_grad = False
        for param in self.neck.parameters():
            param.requires_grad = False
        for param in self.bbox_head.parameters():
            param.requires_grad = False
        # Enable image adapters in the backbone layers
        for name, stage in self.backbone.image_model.named_children():
            if name.startswith("stage"):
                for module_name, module in stage.named_modules():
                    if "ConvAdapter" in module.__class__.__name__:
                        print(f"Unfreezing ConvAdapter in {name}.{module_name}")
                        for param in module.parameters():
                            param.requires_grad = True
        # Enable LORA Conv adapters in the backbone layers
        for name, param in self.backbone.image_model.named_parameters():
            if "lora_A" in name or "lora_B" in name:
                param.requires_grad = True
        # Enable standalone image adapter between backbone and neck
        if hasattr(self, "image_adapters"):
            for idx, adapter in enumerate(self.image_adapters):
                print(f"Unfreezing image_adapters[{idx}]")
                for param in adapter.parameters():
                    param.requires_grad = True
        # Enable MLP text adapter between backbone and neck
        if hasattr(self, "text_adapter"):
            print("Unfreezing text_adapter")
            for param in self.text_adapter.parameters():
                param.requires_grad = True
        # Enable adapters inside text transformer layers
        # LORA
        for name, param in self.backbone.text_model.named_parameters():
            if "lora_A" in name or "lora_B" in name:
                param.requires_grad = True
        # MLP Adapters
        text_model = getattr(self.backbone.text_model.model, "text_model", None)
        if text_model is not None:
            encoder_layers = getattr(text_model.encoder, "layers", [])
            for idx, layer in enumerate(encoder_layers):
                if hasattr(layer, "adapter"):
                    print(f"Unfreezing text adapter in encoder layer {idx}")
                    for param in layer.adapter.parameters():
                        param.requires_grad = True
        # Enable adapters in neck: top-down, bottom-up, and head adapters
        if hasattr(self.neck, "td_adapters"):
            for idx, adapter in enumerate(self.neck.td_adapters):
                print(f"Unfreezing neck.td_adapters[{idx}]")
                for param in adapter.parameters():
                    param.requires_grad = True
        if hasattr(self.neck, "bu_adapters"):
            for idx, adapter in enumerate(self.neck.bu_adapters):
                print(f"Unfreezing neck.bu_adapters[{idx}]")
                for param in adapter.parameters():
                    param.requires_grad = True
        if hasattr(self.neck, "head_adapters"):
            for idx, adapter in enumerate(self.neck.head_adapters):
                print(f"Unfreezing neck.head_adapters[{idx}]")
                for param in adapter.parameters():
                    param.requires_grad = True
        # Enable adapters in the head
        for name, module in self.bbox_head.named_modules():
            if "adapter" in name:
                print(f"Unfreezing {name}")
                for param in module.parameters():
                    param.requires_grad = True
            if "reg_preds" in name:
                print(f"Unfreezing {name}")
                for param in module.parameters():
                    param.requires_grad = True
            if "cls_contrasts" in name:
                print(f"Unfreezing {name}")
                for param in module.parameters():
                    param.requires_grad = True

    def loss(
        self, batch_inputs: Tensor, batch_data_samples: SampleList
    ) -> Union[dict, list]:
        """Calculate losses from a batch of inputs and data samples."""
        self.bbox_head.num_classes = self.num_train_classes
        img_feats, txt_feats, txt_masks = self.extract_feat(
            batch_inputs, batch_data_samples
        )
        losses = self.bbox_head.loss(
            img_feats, txt_feats, txt_masks, batch_data_samples
        )
        return losses

    def predict(
        self, batch_inputs: Tensor, batch_data_samples: SampleList, rescale: bool = True
    ) -> SampleList:
        """Predict results from a batch of inputs and data samples with post-
        processing.
        """
        img_feats, txt_feats, txt_masks = self.extract_feat(
            batch_inputs, batch_data_samples
        )

        self.bbox_head.num_classes = txt_feats[0].shape[0]

        results_list = self.bbox_head.predict(
            img_feats, txt_feats, txt_masks, batch_data_samples, rescale=rescale
        )

        batch_data_samples = self.add_pred_to_datasample(
            batch_data_samples, results_list
        )
        return batch_data_samples

    def reparameterize(self, texts: List[List[str]]) -> None:
        # encode text embeddings into the detector
        self.texts = texts
        self.text_feats = self.backbone.forward_text(texts)
        # self.text_feats, None = self.backbone.forward_text(texts)

    def _forward(
        self, batch_inputs: Tensor, batch_data_samples: OptSampleList = None
    ) -> Tuple[List[Tensor]]:
        """Network forward process. Usually includes backbone, neck and head
        forward without any post-processing.
        """
        img_feats, txt_feats, txt_masks = self.extract_feat(
            batch_inputs, batch_data_samples
        )
        results = self.bbox_head.forward(img_feats, txt_feats, txt_masks)
        return results

    def extract_feat(
        self, batch_inputs: Tensor, batch_data_samples: SampleList
    ) -> Tuple[Tuple[Tensor], Tensor]:
        """Extract features."""
        txt_feats = None
        if batch_data_samples is None:
            texts = self.texts
            txt_feats = self.text_feats
        elif isinstance(batch_data_samples, dict) and "texts" in batch_data_samples:
            texts = batch_data_samples["texts"]
        elif isinstance(batch_data_samples, list) and hasattr(
            batch_data_samples[0], "texts"
        ):
            texts = [data_sample.texts for data_sample in batch_data_samples]
        elif hasattr(self, "text_feats"):
            texts = self.texts
            txt_feats = self.text_feats
        else:
            raise TypeError("batch_data_samples should be dict or list.")
        if txt_feats is not None:
            # forward image only
            img_feats = self.backbone.forward_image(batch_inputs)
        else:
            img_feats, (txt_feats, txt_masks) = self.backbone(batch_inputs, texts)
        # Apply image adapter
        if self.use_image_adapter and hasattr(self, "image_adapters"):
            img_feats = tuple(
                adapter(feat) for adapter, feat in zip(self.image_adapters, img_feats)
            )
        # Apply text adapter
        if (
            self.use_text_adapter
            and hasattr(self, "text_adapter")
            and txt_feats is not None
        ):
            txt_feats = self.text_adapter(txt_feats)
        if self.with_neck:
            if self.mm_neck:
                img_feats = self.neck(img_feats, txt_feats)
            else:
                img_feats = self.neck(img_feats)
        return img_feats, txt_feats, txt_masks


@MODELS.register_module()
class SimpleYOLOWorldDetector(YOLODetector):
    """Implementation of YOLO World Series"""

    def __init__(
        self,
        *args,
        mm_neck: bool = False,
        num_train_classes=80,
        num_test_classes=80,
        prompt_dim=512,
        num_prompts=80,
        embedding_path="",
        use_image_adapter=False,
        use_text_adapter=False,
        reparameterized=False,
        freeze_prompt=False,
        use_mlp_adapter=False,
        **kwargs,
    ) -> None:
        self.mm_neck = mm_neck
        self.num_training_classes = num_train_classes
        self.num_test_classes = num_test_classes
        self.prompt_dim = prompt_dim
        self.num_prompts = num_prompts
        self.reparameterized = reparameterized
        self.freeze_prompt = freeze_prompt
        self.use_mlp_adapter = use_mlp_adapter
        self.use_image_adapter = use_image_adapter
        self.use_text_adapter = use_text_adapter
        super().__init__(*args, **kwargs)

        if not self.reparameterized:
            if len(embedding_path) > 0:
                self.embeddings = torch.nn.Parameter(
                    torch.from_numpy(np.load(embedding_path)).float()
                )
            else:
                # random init
                embeddings = nn.functional.normalize(
                    torch.randn((num_prompts, prompt_dim)), dim=-1
                )
                self.embeddings = nn.Parameter(embeddings)

            if self.freeze_prompt:
                self.embeddings.requires_grad = False
            else:
                self.embeddings.requires_grad = True
            if use_mlp_adapter:
                self.adapter = nn.Sequential(
                    nn.Linear(prompt_dim, prompt_dim * 2),
                    nn.ReLU(True),
                    nn.Linear(prompt_dim * 2, prompt_dim),
                )
            else:
                self.adapter = None
        if self.use_image_adapter:
            self.image_adapters = nn.ModuleList(
                [ConvAdapter(c) for c in [256, 512, 512]]
            )

        if self.use_text_adapter:
            self.text_adapter = MLPAdapter(prompt_dim)

    def loss(
        self, batch_inputs: Tensor, batch_data_samples: SampleList
    ) -> Union[dict, list]:
        """Calculate losses from a batch of inputs and data samples."""
        self.bbox_head.num_classes = self.num_training_classes
        img_feats, txt_feats = self.extract_feat(batch_inputs, batch_data_samples)
        if self.reparameterized:
            losses = self.bbox_head.loss(img_feats, batch_data_samples)
        else:
            losses = self.bbox_head.loss(img_feats, txt_feats, None, batch_data_samples)
        return losses

    def predict(
        self, batch_inputs: Tensor, batch_data_samples: SampleList, rescale: bool = True
    ) -> SampleList:
        """Predict results from a batch of inputs and data samples with post-
        processing.
        """

        img_feats, txt_feats = self.extract_feat(batch_inputs, batch_data_samples)

        self.bbox_head.num_classes = self.num_test_classes
        if self.reparameterized:
            results_list = self.bbox_head.predict(
                img_feats, batch_data_samples, rescale=rescale
            )
        else:
            results_list = self.bbox_head.predict(
                img_feats, txt_feats, None, batch_data_samples, rescale=rescale
            )

        batch_data_samples = self.add_pred_to_datasample(
            batch_data_samples, results_list
        )
        return batch_data_samples

    def _forward(
        self, batch_inputs: Tensor, batch_data_samples: OptSampleList = None
    ) -> Tuple[List[Tensor]]:
        """Network forward process. Usually includes backbone, neck and head
        forward without any post-processing.
        """
        img_feats, txt_feats = self.extract_feat(batch_inputs, batch_data_samples)
        if self.reparameterized:
            results = self.bbox_head.forward(img_feats)
        else:
            results = self.bbox_head.forward(img_feats, txt_feats)
        return results

    def extract_feat(
        self, batch_inputs: Tensor, batch_data_samples: SampleList
    ) -> Tuple[Tuple[Tensor], Tensor]:
        """Extract features."""
        # only image features
        img_feats, _ = self.backbone(batch_inputs, None)
        # for i, feat in enumerate(img_feats):
        #     print(f"[Adapter Debug] img_feats[{i}] shape: {feat.shape}")
        if self.use_image_adapter and hasattr(self, "image_adapters"):
            img_feats = tuple(
                adapter(feat) for adapter, feat in zip(self.image_adapters, img_feats)
            )
        if not self.reparameterized:
            # use embeddings
            txt_feats = self.embeddings[None]
            # if self.adapter is not None:
            #     txt_feats = self.adapter(txt_feats) + txt_feats
            #     txt_feats = nn.functional.normalize(txt_feats, dim=-1, p=2)
            if (
                self.use_text_adapter
                and hasattr(self, "text_adapter")
                and txt_feats is not None
            ):
                txt_feats = self.text_adapter(txt_feats)
            txt_feats = txt_feats.repeat(img_feats[0].shape[0], 1, 1)
        else:
            txt_feats = None
        if self.with_neck:
            if self.mm_neck:
                img_feats = self.neck(img_feats, txt_feats)
            else:
                img_feats = self.neck(img_feats)
        return img_feats, txt_feats
