# -*- coding: utf-8 -*-
"""
DINOv2 帧级特征提取器。

输入:
    keyframes_bgr: (N_kf, H, W, 3) uint8 / float
输出:
    (feat_convlstm, feat_lstm)
    - feat_convlstm: None（当前仅提供序列向量特征）
    - feat_lstm: (N_kf, D) float32，D 由 backbone 决定（如 vits14=384）
"""

from __future__ import absolute_import, division, print_function

import os
from typing import Any, Dict, Optional, Tuple

import numpy as np
import torch
import torch.nn.functional as F


def _resolve_dinov2_name(name: str) -> str:
    # timm 常见 DINOv2 模型名
    aliases = {
        "vits14": "vit_small_patch14_dinov2.lvd142m",
        "vit_small": "vit_small_patch14_dinov2.lvd142m",
        "vitb14": "vit_base_patch14_dinov2.lvd142m",
        "vit_base": "vit_base_patch14_dinov2.lvd142m",
        "vitl14": "vit_large_patch14_dinov2.lvd142m",
        "vit_large": "vit_large_patch14_dinov2.lvd142m",
    }
    key = (name or "").strip().lower()
    return aliases.get(key, key if key else "vit_small_patch14_dinov2.lvd142m")


def _build_torchvision_dinov2(model_key: str):
    """
    优先使用 torchvision 的 DINOv2（通常从 pytorch CDN 下载，网络稳定性优于 HF）。
    返回 (model, out_dim) 或 (None, None)。
    """
    try:
        from torchvision.models import (
            dinov2_vits14,
            dinov2_vitb14,
            dinov2_vitl14,
            Dino_ViTS14_Weights,
            Dino_ViTB14_Weights,
            Dino_ViTL14_Weights,
        )
    except Exception:
        return None, None

    key = (model_key or "").strip().lower()
    if key in ("vits14", "vit_small"):
        m = dinov2_vits14(weights=Dino_ViTS14_Weights.DEFAULT)
        return m, 384
    if key in ("vitb14", "vit_base"):
        m = dinov2_vitb14(weights=Dino_ViTB14_Weights.DEFAULT)
        return m, 768
    if key in ("vitl14", "vit_large"):
        m = dinov2_vitl14(weights=Dino_ViTL14_Weights.DEFAULT)
        return m, 1024
    return None, None


def _build_torchhub_dinov2(model_key: str):
    """
    尝试用 torch.hub 加载官方 dinov2（通常不走 HF）。
    返回 (model, out_dim) 或 (None, None)。
    """
    key = (model_key or "").strip().lower()
    hub_name = {
        "vits14": "dinov2_vits14",
        "vit_small": "dinov2_vits14",
        "vitb14": "dinov2_vitb14",
        "vit_base": "dinov2_vitb14",
        "vitl14": "dinov2_vitl14",
        "vit_large": "dinov2_vitl14",
    }.get(key, "dinov2_vits14")
    out_dim = {
        "dinov2_vits14": 384,
        "dinov2_vitb14": 768,
        "dinov2_vitl14": 1024,
    }[hub_name]
    try:
        m = torch.hub.load("facebookresearch/dinov2", hub_name, pretrained=True, trust_repo=True)
        return m, out_dim
    except Exception:
        return None, None


def build_dinov2_feature_extractor(config: Optional[Dict[str, Any]] = None):
    """
    构建 DINOv2 提取器。
    可选配置:
      feature.dinov2_model: vits14 / vitb14 / vitl14 或 timm 全名
      feature.dinov2_img_size: 默认 224
      feature.dinov2_batch_size: 默认 32
      feature.dinov2_device: "cuda" / "cpu"（默认自动）
    """
    cfg = config or {}
    fcfg = cfg.get("feature") or {}
    model_key = str(fcfg.get("dinov2_model", "vits14"))
    model_name = _resolve_dinov2_name(model_key)
    local_weights = fcfg.get("dinov2_local_weights", None)
    # DINOv2 原始输入通常为 518；有些权重/实现会要求不同尺寸
    img_size = int(fcfg.get("dinov2_img_size", 518))
    batch_size = int(fcfg.get("dinov2_batch_size", 32))
    device_str = str(fcfg.get("dinov2_device", "auto")).lower()
    if device_str == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(device_str)

    model = None
    tv_dim = None

    # 1) 本地权重优先：避免任何联网请求
    if local_weights:
        local_weights = os.path.normpath(os.path.expanduser(str(local_weights)))
        if not os.path.isfile(local_weights):
            raise FileNotFoundError("dinov2_local_weights 文件不存在: {}".format(local_weights))
        try:
            import timm
        except Exception as e:
            raise ImportError("需要安装 timm（或使用支持 DINOv2 的 torchvision）：pip install timm --no-deps") from e

        model = timm.create_model(model_name, pretrained=False, num_classes=0, global_pool="")
        if local_weights.lower().endswith(".safetensors"):
            try:
                from safetensors.torch import load_file as safe_load_file
            except Exception as e:
                raise ImportError("加载 .safetensors 需要 safetensors 包") from e
            state = safe_load_file(local_weights)
        else:
            state = torch.load(local_weights, map_location="cpu")
            if isinstance(state, dict) and "state_dict" in state and isinstance(state["state_dict"], dict):
                state = state["state_dict"]
        # 兼容部分 checkpoint 的 module. 前缀
        if isinstance(state, dict) and any(k.startswith("module.") for k in state.keys()):
            state = {k.replace("module.", "", 1): v for k, v in state.items()}
        missing, unexpected = model.load_state_dict(state, strict=False)
        if len(missing) > 20:
            raise RuntimeError(
                "本地权重与模型结构不匹配，missing_keys过多: {} (示例: {})".format(
                    len(missing), missing[:5]
                )
            )
        print("[DINOv2] 使用本地权重: {}".format(local_weights), flush=True)
    else:
        # 2) torchvision（若当前版本支持）
        model, tv_dim = _build_torchvision_dinov2(model_key)
        # 3) torch.hub（官方仓库）
        if model is None:
            model, tv_dim = _build_torchhub_dinov2(model_key)
        # 4) timm + 预训练（通常会走 HF）
        if model is None:
            try:
                import timm
            except Exception as e:
                raise ImportError("需要安装 timm（或使用支持 DINOv2 的 torchvision）：pip install timm --no-deps") from e
            model = timm.create_model(model_name, pretrained=True, num_classes=0, global_pool="")
            tv_dim = None

    # 从模型配置自动推断输入尺寸，避免 224 vs 518 这类不匹配
    try:
        default_cfg = getattr(model, "default_cfg", {}) or {}
        input_size = default_cfg.get("input_size", None)
        # input_size: (3, H, W)
        if isinstance(input_size, (list, tuple)) and len(input_size) == 3:
            img_size = int(input_size[1])
    except Exception:
        pass
    model.eval().to(device)

    # DINOv2 常用归一化（ImageNet）
    mean = torch.tensor([0.485, 0.456, 0.406], dtype=torch.float32, device=device).view(1, 3, 1, 1)
    std = torch.tensor([0.229, 0.224, 0.225], dtype=torch.float32, device=device).view(1, 3, 1, 1)

    @torch.no_grad()
    def extractor(keyframes_bgr: np.ndarray, config: Optional[Dict] = None) -> Tuple[Optional[np.ndarray], Optional[np.ndarray]]:
        if keyframes_bgr is None or keyframes_bgr.size == 0:
            return None, None

        arr = keyframes_bgr
        if arr.dtype != np.uint8:
            arr = np.clip(arr, 0, 255).astype(np.uint8)

        # BGR -> RGB, NHWC -> NCHW
        x = arr[..., ::-1].copy()
        x = torch.from_numpy(x).to(device=device, dtype=torch.float32).permute(0, 3, 1, 2) / 255.0
        x = F.interpolate(x, size=(img_size, img_size), mode="bilinear", align_corners=False)
        x = (x - mean) / std

        outs = []
        n = x.shape[0]
        for i in range(0, n, batch_size):
            xb = x[i : i + batch_size]
            # num_classes=0, global_pool="" 时通常返回 token 序列 [B, T, C]
            y = model(xb)
            if y.dim() == 2 and tv_dim is not None:
                # torchvision DINOv2 常见输出: [B, C]
                pass
            elif y.dim() == 3:
                # 取 CLS token；若无 CLS 可改均值池化
                y = y[:, 0, :]
            elif y.dim() == 4:
            # 兜底：空间均值池化
                y = y.mean(dim=(2, 3))
            outs.append(y)

        feat = torch.cat(outs, dim=0).detach().cpu().numpy().astype(np.float32)
        return None, feat

    return extractor

