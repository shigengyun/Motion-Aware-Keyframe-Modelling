# -*- coding: utf-8 -*-
"""
VGG16 frame-level feature extractor (PyTorch / torchvision).

Input:
    keyframes_bgr: (N_kf, H, W, 3) uint8 / float
Output:
    (feat_convlstm, feat_lstm)
    - feat_convlstm: (N_kf, 7, 9, 512) float32 — last conv block output
      (frames are resized to 224x288 so the 32x-downsampled map is 7x9)
    - feat_lstm:     (N_kf, 32256)   float32 — the same features flattened

Note: the original experiments used a Keras (TF1) VGG16; this is a
torchvision re-implementation with the same output layout.
"""
from __future__ import absolute_import, division, print_function

from typing import Any, Dict, Optional, Tuple

import numpy as np
import torch
import torch.nn.functional as F

VGG_INPUT_H, VGG_INPUT_W = 224, 288  # -> conv5 map of (7, 9, 512)


def build_vgg_feature_extractor(config: Optional[Dict[str, Any]] = None):
    """
    Build the VGG16 conv-feature extractor.

    Optional config keys:
      feature.vgg_device: "cuda" / "cpu" / "auto" (default auto)
    """
    from torchvision.models import vgg16, VGG16_Weights

    cfg = config or {}
    fcfg = cfg.get("feature") or {}
    device_str = str(fcfg.get("vgg_device", "auto")).lower()
    if device_str == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(device_str)

    model = vgg16(weights=VGG16_Weights.IMAGENET1K_V1).features.eval().to(device)

    mean = torch.tensor([0.485, 0.456, 0.406], device=device).view(1, 3, 1, 1)
    std = torch.tensor([0.229, 0.224, 0.225], device=device).view(1, 3, 1, 1)

    @torch.no_grad()
    def extractor(
        keyframes_bgr: np.ndarray,
        config: Optional[Dict[str, Any]] = None,
    ) -> Tuple[Optional[np.ndarray], Optional[np.ndarray]]:
        if keyframes_bgr is None or keyframes_bgr.size == 0:
            return None, None

        arr = keyframes_bgr
        if arr.dtype != np.uint8:
            arr = np.clip(arr, 0, 255).astype(np.uint8)

        # BGR -> RGB, NHWC -> NCHW
        x = arr[..., ::-1].copy()
        x = torch.from_numpy(x).to(device=device, dtype=torch.float32).permute(0, 3, 1, 2) / 255.0
        x = F.interpolate(x, size=(VGG_INPUT_H, VGG_INPUT_W), mode="bilinear", align_corners=False)
        x = (x - mean) / std

        y = model(x)  # (N, 512, 7, 9)
        feat_conv = y.permute(0, 2, 3, 1).contiguous().cpu().numpy().astype(np.float32)
        feat_lstm = feat_conv.reshape(feat_conv.shape[0], -1)
        return feat_conv, feat_lstm

    return extractor


__all__ = ["build_vgg_feature_extractor"]
