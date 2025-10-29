import math
from collections import OrderedDict
from typing import Dict, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
import timm
from detectron2.config import CfgNode
from detectron2.modeling.backbone import BACKBONE_REGISTRY, Backbone
from detectron2.layers import ShapeSpec
from mask2former.modeling.pixel_decoder.ops.modules import MSDeformAttn


def _resolve_patch_size(vit_model: nn.Module) -> int:
    patch_embed = getattr(vit_model, "patch_embed", None)
    if patch_embed is None:
        raise AttributeError("Prov-GigaPath encoder lacks `patch_embed` attribute")
    patch_size = getattr(patch_embed, "patch_size", None)
    if patch_size is None:
        raise AttributeError("Unable to read `patch_size` from Prov-GigaPath encoder")
    if isinstance(patch_size, (tuple, list)):
        return int(patch_size[0])
    return int(patch_size)


def _resolve_embed_dim(vit_model: nn.Module) -> int:
    for attr in ("embed_dim", "num_features", "num_chans"):
        if hasattr(vit_model, attr):
            return int(getattr(vit_model, attr))
    raise AttributeError("Unable to infer embedding dimension from Prov-GigaPath encoder")


def _build_reference_points(height: int, width: int, device: torch.device) -> torch.Tensor:
    y, x = torch.meshgrid(
        torch.linspace(0.5, height - 0.5, height, device=device),
        torch.linspace(0.5, width - 0.5, width, device=device),
        indexing="ij",
    )
    ref = torch.stack((x / width, y / height), dim=-1).reshape(-1, 1, 2)
    return ref


class AdapterBlock(nn.Module):
    """
    ViT-Adapter building block: MSDeformAttn + FFN on flattened tokens, following ADE20K configs.
    """

    def __init__(self, channels: int, num_heads: int = 8, num_points: int = 4):
        super().__init__()
        self.norm1 = nn.LayerNorm(channels)
        self.attn = MSDeformAttn(
            d_model=channels,
            n_heads=num_heads,
            n_levels=1,
            n_points=num_points,
        )
        self.norm2 = nn.LayerNorm(channels)
        self.ffn = nn.Sequential(
            nn.Linear(channels, channels * 4),
            nn.GELU(),
            nn.Linear(channels * 4, channels),
        )

    def forward(self, feat: torch.Tensor) -> torch.Tensor:
        b, c, h, w = feat.shape
        tokens = feat.permute(0, 2, 3, 1).reshape(b, h * w, c)

        reference = _build_reference_points(h, w, feat.device).repeat(b, 1, 1, 1)
        spatial_shapes = torch.as_tensor([[h, w]], dtype=torch.long, device=feat.device)
        level_start_index = torch.zeros(1, dtype=torch.long, device=feat.device)

        query = self.norm1(tokens)
        attn_out = self.attn(query, reference, tokens, spatial_shapes, level_start_index, None)
        tokens = tokens + attn_out
        tokens = tokens + self.ffn(self.norm2(tokens))

        return tokens.view(b, h, w, c).permute(0, 3, 1, 2).contiguous()


class MultiScaleAdapter(nn.Module):
    """
    Project ViT features to a four-level pyramid aligned with strides 4/8/16/32 expected by Mask2Former.
    """

    _LEVEL_NAMES = ("res2", "res3", "res4", "res5")
    _STRIDES = (4, 8, 16, 32)

    def __init__(self, embed_dim: int, out_channels: int = 256, num_heads: int = 8):
        super().__init__()
        self.proj = nn.Conv2d(embed_dim, out_channels, kernel_size=1)
        self.bridge_norm = nn.GroupNorm(32, out_channels)
        self.blocks = nn.ModuleDict(
            {name: AdapterBlock(out_channels, num_heads=num_heads) for name in self._LEVEL_NAMES}
        )

    @staticmethod
    def _target_size(input_hw: Tuple[int, int], stride: int) -> Tuple[int, int]:
        h, w = input_hw
        return (max(1, math.ceil(h / stride)), max(1, math.ceil(w / stride)))

    def forward(self, feat: torch.Tensor, input_hw: Tuple[int, int]) -> OrderedDict:
        base = self.bridge_norm(self.proj(feat))
        outputs = OrderedDict()
        for name, stride in zip(self._LEVEL_NAMES, self._STRIDES):
            target_size = self._target_size(input_hw, stride)
            if base.shape[-2:] != target_size:
                level = F.interpolate(base, size=target_size, mode="bilinear", align_corners=False)
            else:
                level = base
            outputs[name] = self.blocks[name](level)
        return outputs


class ProvGigaPathBackbone(Backbone):
    """
    Detectron2 backbone that adapts the Prov-GigaPath tile encoder for Mask2Former.
    """

    def __init__(self, vit_model: nn.Module, patch_size: int, out_channels: int = 256):
        super().__init__()
        self.vit = vit_model
        self.patch_size = patch_size
        embed_dim = _resolve_embed_dim(vit_model)
        self.adapter = MultiScaleAdapter(embed_dim, out_channels)
        self.out_channels = out_channels
        self._set_output_shapes()

    def _set_output_shapes(self) -> None:
        self._out_feature_strides = {
            "res2": 4,
            "res3": 8,
            "res4": 16,
            "res5": 32,
        }
        self._out_feature_channels = {
            name: self.out_channels for name in self._out_feature_strides.keys()
        }

    def forward_features(self, x: torch.Tensor) -> torch.Tensor:
        outputs = self.vit.forward_features(x)
        if isinstance(outputs, (tuple, list)):
            tokens = outputs[-1]
        else:
            tokens = outputs
        return tokens

    def forward(self, x: torch.Tensor) -> Dict[str, torch.Tensor]:
        b = x.size(0)
        input_h, input_w = x.shape[-2:]
        tokens = self.forward_features(x)
        token_count = tokens.shape[1]
        grid = int(math.isqrt(token_count))
        if grid * grid != token_count:
            grid = int(math.isqrt(token_count - 1))
            if grid * grid != token_count - 1:
                raise ValueError("Token sequence cannot be reshaped to a square grid")
            tokens = tokens[:, 1:, :]
            token_count -= 1

        feat = tokens.view(b, grid, grid, -1).permute(0, 3, 1, 2).contiguous()
        return self.adapter(feat, (input_h, input_w))

    def output_shape(self) -> Dict[str, ShapeSpec]:
        return {
            name: ShapeSpec(channels=self._out_feature_channels[name], stride=self._out_feature_strides[name])
            for name in self._out_feature_channels
        }


@BACKBONE_REGISTRY.register()
def build_prov_vit_adapter_backbone(cfg: CfgNode, input_shape: Optional[ShapeSpec] = None) -> Backbone:
    model_id = cfg.MODEL.PROV_GIGAPATH.MODEL_NAME
    checkpoint_path = cfg.MODEL.PROV_GIGAPATH.WEIGHTS
    img_size = cfg.INPUT.CROP.SIZE

    try:
        if checkpoint_path:
            vit = timm.create_model(model_id, pretrained=False, checkpoint_path=checkpoint_path, img_size=img_size)
        else:
            vit = timm.create_model(model_id, pretrained=True, img_size=img_size)
    except Exception as exc:  # noqa: BLE001
        raise RuntimeError(
            f"Failed to load Prov-GigaPath encoder '{model_id}'. "
            "Ensure HF_TOKEN is set or provide MODEL.PROV_GIGAPATH.WEIGHTS."
        ) from exc

    if hasattr(vit, "reset_classifier"):
        vit.reset_classifier(0)

    patch_size = _resolve_patch_size(vit)
    out_channels = cfg.MODEL.PROV_GIGAPATH.OUT_CHANNELS
    return ProvGigaPathBackbone(vit, patch_size, out_channels)
