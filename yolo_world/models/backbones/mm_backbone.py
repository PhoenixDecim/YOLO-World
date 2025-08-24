# Copyright (c) Tencent Inc. All rights reserved.
import itertools
from typing import List, Sequence, Tuple
import torch
from torch import Tensor
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.modules.batchnorm import _BatchNorm
from mmengine.model import BaseModule
from mmyolo.registry import MODELS
from mmdet.utils import OptMultiConfig, ConfigType
from transformers import AutoTokenizer, AutoModel, CLIPTextConfig
from transformers import CLIPTextModelWithProjection as CLIPTP


class TextAdapter(nn.Module):
    def __init__(self, hidden_size, bottleneck_dim=64):
        super().__init__()
        self.down_proj = nn.Linear(hidden_size, bottleneck_dim)
        self.act = nn.ReLU()
        self.up_proj = nn.Linear(bottleneck_dim, hidden_size)
        self.dropout = nn.Dropout(0.1)

    def forward(self, x):
        return x + self.dropout(self.up_proj(self.act(self.down_proj(x))))


class LoRALinear(nn.Module):
    def __init__(self, original_linear, r=4, alpha=8, dropout=0.05):
        super().__init__()
        self.original = original_linear
        self.r = r
        self.alpha = alpha if alpha is not None else r
        self.dropout = nn.Dropout(dropout)
        self.lora_A = nn.Parameter(torch.randn((r, original_linear.in_features)) * 0.01)
        self.lora_B = nn.Parameter(
            torch.randn((original_linear.out_features, r)) * 0.01
        )
        # Scaling
        self.scaling = alpha / r

    def forward(self, x):
        base = self.original(x)
        lora_out = F.linear(self.dropout(x), self.lora_A)
        lora_out = F.linear(lora_out, self.lora_B)
        return base + self.scaling * lora_out


@MODELS.register_module()
class HuggingVisionBackbone(BaseModule):
    def __init__(
        self,
        model_name: str,
        out_indices: Sequence[int] = (0, 1, 2, 3),
        norm_eval: bool = True,
        frozen_modules: Sequence[str] = (),
        init_cfg: OptMultiConfig = None,
    ) -> None:

        super().__init__(init_cfg=init_cfg)

        self.norm_eval = norm_eval
        self.frozen_modules = frozen_modules
        self.model = AutoModel.from_pretrained(model_name, local_files_only=True)

        self._freeze_modules()

    def forward(self, image: Tensor) -> Tuple[Tensor]:
        encoded_dict = self.image_model(pixel_values=image, output_hidden_states=True)
        hidden_states = encoded_dict.hidden_states
        img_feats = encoded_dict.get("reshaped_hidden_states", hidden_states)
        img_feats = [img_feats[i] for i in self.image_out_indices]
        return tuple(img_feats)

    def _freeze_modules(self):
        for name, module in self.model.named_modules():
            for frozen_name in self.frozen_modules:
                if name.startswith(frozen_name):
                    module.eval()
                    for param in module.parameters():
                        param.requires_grad = False
                    break

    def train(self, mode=True):
        super().train(mode)
        self._freeze_modules()
        if mode and self.norm_eval:
            for m in self.modules():
                # trick: eval have effect on BatchNorm only
                if isinstance(m, _BatchNorm):
                    m.eval()


@MODELS.register_module()
class HuggingCLIPLanguageBackbone(BaseModule):
    def __init__(
        self,
        model_name: str,
        frozen_modules: Sequence[str] = (),
        dropout: float = 0.0,
        add_mask: bool = False,
        use_text_adapter: bool = False,
        use_lora: bool = False,
        lora_rank: int = 8,
        lora_inject_layers: int = 4,
        adapter_dim: int = 64,
        adapter_inject_layers: int = 4,
        training_use_cache: bool = False,
        init_cfg: OptMultiConfig = None,
    ) -> None:

        super().__init__(init_cfg=init_cfg)
        self.use_text_adapter = use_text_adapter
        self.adapter_dim = adapter_dim
        self.use_lora = use_lora
        self.lora_inject_layers = lora_inject_layers
        self.frozen_modules = frozen_modules
        self.training_use_cache = training_use_cache
        self.add_mask = add_mask
        self.tokenizer = AutoTokenizer.from_pretrained(
            model_name, local_files_only=True
        )
        clip_config = CLIPTextConfig.from_pretrained(
            model_name, attention_dropout=dropout, local_files_only=True
        )
        self.model = CLIPTP.from_pretrained(
            model_name, config=clip_config, local_files_only=True
        )
        if self.use_lora:
            total_layers = len(self.model.text_model.encoder.layers)
            target_layers = range(total_layers - lora_inject_layers, total_layers)
            for idx, layer in enumerate(self.model.text_model.encoder.layers):
                if idx in target_layers:
                    attn = layer.self_attn
                    attn.q_proj = LoRALinear(attn.q_proj, r=lora_rank, alpha=lora_rank)
                    attn.v_proj = LoRALinear(attn.v_proj, r=lora_rank, alpha=lora_rank)
        if self.use_text_adapter:
            self._inject_adapters(adapter_inject_layers)
            self._patch_transformer_blocks(adapter_inject_layers)
        self._freeze_modules()

    def _inject_adapters(self, n=4):
        total_layers = len(self.model.text_model.encoder.layers)
        inject_from = total_layers - n

        for idx, layer in enumerate(self.model.text_model.encoder.layers):
            if idx >= inject_from:
                hidden_size = layer.self_attn.out_proj.out_features
                adapter = TextAdapter(hidden_size, self.adapter_dim)
                layer.adapter = adapter

    def _patch_transformer_blocks(self, n=4):
        total_layers = len(self.model.text_model.encoder.layers)
        patch_from = total_layers - n

        for idx, layer in enumerate(self.model.text_model.encoder.layers):
            if idx >= patch_from:
                original_forward = layer.forward
                adapter = layer.adapter

                def new_forward(x, *args, **kwargs):
                    outputs = original_forward(x, *args, **kwargs)
                    hidden_states = outputs[0]
                    hidden_states = adapter(hidden_states)
                    return (hidden_states,) + outputs[1:]

                layer.forward = new_forward

    def forward_tokenizer(self, texts):
        if not hasattr(self, "text"):
            text = list(itertools.chain(*texts))
            text = self.tokenizer(text=text, return_tensors="pt", padding=True)
            self.text = text.to(device=self.model.device)
        return self.text

    def forward(self, text: List[List[str]]) -> Tensor:
        num_per_batch = [len(t) for t in text]
        assert max(num_per_batch) == min(
            num_per_batch
        ), "number of sequences not equal in batch"
        text = list(itertools.chain(*text))
        if self.add_mask:
            text_mask = torch.tensor(
                [x != self.pad_value for x in text], requires_grad=False
            ).to(self.model.device)
        text = self.tokenizer(
            text=text,
            return_tensors="pt",
            padding=True,
        )
        text = text.to(device=self.model.device)
        if len(self.frozen_modules) > 0:
            with torch.no_grad():
                txt_outputs = self.model(**text)
                txt_feats = txt_outputs.text_embeds
        else:
            txt_outputs = self.model(**text)
            txt_feats = txt_outputs.text_embeds

        txt_feats = txt_feats / txt_feats.norm(p=2, dim=-1, keepdim=True)
        txt_feats = txt_feats.reshape(-1, num_per_batch[0], txt_feats.shape[-1])
        if self.add_mask:
            text_mask = text_mask.reshape(-1, num_per_batch[0]).to(txt_feats)
        else:
            text_mask = None
        return txt_feats, text_mask

    def _freeze_modules(self):

        if len(self.frozen_modules) == 0:
            # not freeze
            return
        if self.frozen_modules[0] == "all":
            self.model.eval()
            for _, module in self.model.named_modules():
                module.eval()
                for param in module.parameters():
                    param.requires_grad = False
            return
        for name, module in self.model.named_modules():
            for frozen_name in self.frozen_modules:
                if name.startswith(frozen_name):
                    module.eval()
                    for param in module.parameters():
                        param.requires_grad = False
                    break

    def train(self, mode=True):
        super().train(mode)
        self._freeze_modules()


@MODELS.register_module()
class PseudoLanguageBackbone(BaseModule):
    """Pseudo Language Backbone
    Args:
        text_embed_path (str): path to the text embedding file
    """

    def __init__(
        self,
        text_embed_path: str = "",
        test_embed_path: str = None,
        init_cfg: OptMultiConfig = None,
    ):
        super().__init__(init_cfg)
        # {text:embed}
        self.text_embed = torch.load(text_embed_path, map_location="cpu")
        if test_embed_path is None:
            self.test_embed = self.text_embed
        else:
            self.test_embed = torch.load(test_embed_path)
        self.register_buffer(
            "buff",
            torch.zeros(
                [
                    1,
                ]
            ),
        )

    def forward_cache(self, text: List[List[str]]) -> Tensor:
        if not hasattr(self, "cache"):
            self.cache = self.forward_text(text)
        return self.cache

    def forward(self, text: List[List[str]]) -> Tensor:
        if self.training:
            return self.forward_text(text)
        else:
            return self.forward_cache(text)

    def forward_text(self, text: List[List[str]]) -> Tensor:
        num_per_batch = [len(t) for t in text]
        assert max(num_per_batch) == min(
            num_per_batch
        ), "number of sequences not equal in batch"
        text = list(itertools.chain(*text))
        if self.training:
            text_embed_dict = self.text_embed
        else:
            text_embed_dict = self.test_embed
        text_embeds = torch.stack([text_embed_dict[x.split("/")[0]] for x in text])
        # requires no grad and force to float
        text_embeds = text_embeds.to(self.buff.device).requires_grad_(False).float()
        text_embeds = text_embeds.reshape(-1, num_per_batch[0], text_embeds.shape[-1])
        return text_embeds


@MODELS.register_module()
class MultiModalYOLOBackbone(BaseModule):
    def __init__(
        self,
        image_model: ConfigType,
        text_model: ConfigType,
        frozen_stages: int = -1,
        with_text_model: bool = True,
        init_cfg: OptMultiConfig = None,
    ) -> None:
        super().__init__(init_cfg)
        self.with_text_model = with_text_model
        self.image_model = MODELS.build(image_model)
        if self.with_text_model:
            self.text_model = MODELS.build(text_model)
        else:
            self.text_model = None
        self.frozen_stages = frozen_stages
        self._freeze_stages()

    def _freeze_stages(self):
        """Freeze the parameters of the specified stage so that they are no
        longer updated."""
        if self.frozen_stages >= 0:
            for i in range(self.frozen_stages + 1):
                m = getattr(self.image_model, self.image_model.layers[i])
                m.eval()
                for param in m.parameters():
                    param.requires_grad = False

    def train(self, mode: bool = True):
        """Convert the model into training mode while keep normalization layer
        frozen."""
        super().train(mode)
        self._freeze_stages()

    def forward(
        self, image: Tensor, text: List[List[str]]
    ) -> Tuple[Tuple[Tensor], Tensor]:
        img_feats = self.image_model(image)
        if text is not None and self.with_text_model:
            txt_feats = self.text_model(text)
            return img_feats, txt_feats
        else:
            return img_feats, None

    def forward_text(self, text: List[List[str]]) -> Tensor:
        assert self.with_text_model, "forward_text() requires a text model"
        txt_feats = self.text_model(text)
        return txt_feats

    def forward_image(self, image: Tensor) -> Tuple[Tensor]:
        return self.image_model(image)
