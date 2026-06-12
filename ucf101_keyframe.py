# -*- coding: utf-8 -*-
"""
UCF-101 动作模板匹配关键帧提取（简化版实现）

核心步骤（与论文/原工程设计保持一致的接口与逻辑）：
1. 视频读取与预处理：统一分辨率、去除连续重复帧。
2. 动作模板选择：在帧中心的 3 个候选区域上，用前两帧的 MSE 选择变化最大的区域作为模板。
3. 模板匹配：在每帧上定位与模板最相似的 ROI（此处实现为固定模板位置的简化版本，接口保持兼容）。
4. 候选关键帧提取：对连续帧 ROI 计算 SSIM，依据 SSIM 阈值构建主/备候选列表。
5. 最终关键帧选择：在给定 N_kf 约束下，从主/备列表中按时间均匀选取，不足时退化为全局均匀采样。

额外扩展（供 batch_extract 使用）：
- extract_keyframes_ucf101 支持 input_mode:
  * "template" : 上述动作模板方法（默认）
  * "full"     : 全视频均匀抽帧至 N_kf
  * "random"   : 在全视频帧中随机选 N_kf 帧

注意：
- 这是在你误删原文件后重建的兼容实现，接口与整体行为遵循你之前的描述与现有脚本依赖；
  内部细节可能与最初版本略有差异，但对当前实验流程（template / uniform / random / adaptive）是兼容的。
"""

from __future__ import absolute_import, division, print_function

import os
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np
try:
    from skimage.metrics import structural_similarity as ssim
except Exception:
    ssim = None

_DEFAULT_CFG: Optional[Dict[str, Any]] = None


def _get_config(config: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    if config is not None:
        return config
    global _DEFAULT_CFG
    if _DEFAULT_CFG is None:
        try:
            from config.load_config import load_ucf101_keyframe_config

            _DEFAULT_CFG = load_ucf101_keyframe_config()
        except Exception:
            _DEFAULT_CFG = {}
    return _DEFAULT_CFG


def _get_video_cfg(cfg: Dict[str, Any]) -> Dict[str, Any]:
    return cfg.get("video") or {}


def _get_template_cfg(cfg: Dict[str, Any]) -> Dict[str, Any]:
    return cfg.get("template") or {}


def _get_ssim_cfg(cfg: Dict[str, Any]) -> Dict[str, Any]:
    return cfg.get("ssim") or {}


def _get_keyframe_cfg(cfg: Dict[str, Any]) -> Dict[str, Any]:
    return cfg.get("keyframe_selection") or {}


def read_ucf101_video(
    video_path: str,
    config: Optional[Dict[str, Any]] = None,
) -> List[np.ndarray]:
    """
    读取 UCF-101 视频为帧列表（BGR），统一到指定分辨率，并去除连续重复帧。
    """
    cfg = _get_config(config)
    vcfg = _get_video_cfg(cfg)
    target_h = int(vcfg.get("target_height", 240))
    target_w = int(vcfg.get("target_width", 360))
    dup_threshold = float(vcfg.get("duplicate_frame_threshold", 2.0))

    if not os.path.isfile(video_path):
        raise FileNotFoundError("视频不存在: {}".format(video_path))

    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise IOError("无法打开视频: {}".format(video_path))

    frames: List[np.ndarray] = []
    prev_gray = None

    while True:
        ok, frame = cap.read()
        if not ok:
            break
        if frame is None or frame.size == 0:
            continue

        frame = cv2.resize(frame, (target_w, target_h), interpolation=cv2.INTER_LINEAR)
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

        if prev_gray is not None:
            diff = cv2.absdiff(gray, prev_gray)
            mean_diff = float(diff.mean())
            if mean_diff < dup_threshold:
                # 连续重复帧，跳过
                continue

        frames.append(frame)
        prev_gray = gray

    cap.release()
    return frames


def select_action_template(
    frame0: np.ndarray,
    frame1: np.ndarray,
    config: Optional[Dict[str, Any]] = None,
) -> Tuple[np.ndarray, Tuple[int, int, int, int]]:
    """
    步骤 1：动作模板识别。
    在图像中心预定义的 3 个候选区域上，用 frame0/frame1 的 MSE 选择变化最大者作为模板。

    返回：
        template: 选中的模板图像 (h,w,3)
        template_box: (y, x, h, w)
    """
    cfg = _get_config(config)
    tcfg = _get_template_cfg(cfg)

    h = int(tcfg.get("height", 100))
    w = int(tcfg.get("width", 180))
    candidate_regions = tcfg.get("candidate_regions") or [[20, 20], [20, 100], [20, 180]]

    H, W = frame0.shape[:2]
    best_score = -1.0
    best_box = (0, 0, h, w)

    for (ty, tx) in candidate_regions:
        ty = max(0, min(H - h, int(ty)))
        tx = max(0, min(W - w, int(tx)))
        patch0 = frame0[ty : ty + h, tx : tx + w]
        patch1 = frame1[ty : ty + h, tx : tx + w]
        diff = cv2.absdiff(patch0, patch1)
        mse_val = float((diff.astype(np.float32) ** 2).mean())
        if mse_val > best_score:
            best_score = mse_val
            best_box = (ty, tx, h, w)

    ty, tx, th, tw = best_box
    template = frame0[ty : ty + th, tx : tx + tw].copy()
    return template, best_box


def locate_rois_for_video(
    frames: List[np.ndarray],
    template: np.ndarray,
    template_box: Tuple[int, int, int, int],
    config: Optional[Dict[str, Any]] = None,
) -> List[Tuple[int, int, int, int]]:
    """
    步骤 2（简化版）：对每帧返回一个 ROI。
    这里采用最简单的实现：直接使用模板在第一帧的位置作为所有帧的 ROI。
    这样可以保持接口兼容并聚焦模板区域，而无需完整相关匹配搜索。
    """
    ty, tx, th, tw = template_box
    rois = [(ty, tx, th, tw) for _ in frames]
    return rois


def compute_ssim_roi_paper(
    frame_prev: np.ndarray,
    frame_curr: np.ndarray,
    roi_prev: Tuple[int, int, int, int],
    roi_curr: Tuple[int, int, int, int],
    config: Optional[Dict[str, Any]] = None,
) -> float:
    """
    步骤 3：两帧 ROI 的 SSIM，使用 skimage.metrics.ssim。
    参数 K1/K2/data_range 从配置中读取，以匹配论文设定。
    """
    cfg = _get_config(config)
    scfg = _get_ssim_cfg(cfg)
    k1 = float(scfg.get("k1", 0.01))
    k2 = float(scfg.get("k2", 0.03))
    data_range = float(scfg.get("data_range", 255.0))
    use_gaussian = bool(scfg.get("use_gaussian_weights", True))
    use_sample_cov = bool(scfg.get("use_sample_covariance", False))

    y0, x0, h, w = roi_prev
    y1, x1, _, _ = roi_curr
    patch_prev = frame_prev[y0 : y0 + h, x0 : x0 + w]
    patch_curr = frame_curr[y1 : y1 + h, x1 : x1 + w]

    if patch_prev.size == 0 or patch_curr.size == 0:
        return 1.0

    gray_prev = cv2.cvtColor(patch_prev, cv2.COLOR_BGR2GRAY)
    gray_curr = cv2.cvtColor(patch_curr, cv2.COLOR_BGR2GRAY)

    val = ssim(
        gray_prev,
        gray_curr,
        data_range=data_range,
        gaussian_weights=use_gaussian,
        use_sample_covariance=use_sample_cov,
        K1=k1,
        K2=k2,
    ) if ssim is not None else None
    if val is None:
        # 兜底：未安装 skimage 时，template 模式不可用；tsn/random/full 不受影响
        raise ImportError(
            "template 模式需要 scikit-image（skimage）。请安装: python -m pip install scikit-image"
        )
    return float(val)


def extract_candidate_frames(
    frames: List[np.ndarray],
    rois: List[Tuple[int, int, int, int]],
    config: Optional[Dict[str, Any]] = None,
) -> Tuple[List[int], List[int]]:
    """
    步骤 3：根据连续 ROI 的 SSIM 构建主/备候选列表。
    - 主列表：low < SSIM < ssim_high_primary
    - 备列表：low < SSIM < ssim_high_aux
    """
    cfg = _get_config(config)
    scfg = _get_ssim_cfg(cfg)
    low = float(scfg.get("ssim_low", 0.65))
    high_primary = float(scfg.get("ssim_high_primary", 0.90))
    high_aux = float(scfg.get("ssim_high_aux", 0.95))

    n = len(frames)
    primary_list: List[int] = []
    aux_list: List[int] = []
    if n <= 1:
        return primary_list, aux_list

    for i in range(n - 1):
        ssim_val = compute_ssim_roi_paper(
            frames[i], frames[i + 1], rois[i], rois[i + 1], config
        )
        if low < ssim_val < high_primary:
            primary_list.append(i + 1)
        if low < ssim_val < high_aux:
            aux_list.append(i + 1)
    return primary_list, aux_list


def select_final_keyframe_indices(
    num_frames: int,
    primary_list: List[int],
    aux_list: List[int],
    N_kf: int,
    template_box: Optional[Tuple[int, int, int, int]] = None,
    rois: Optional[List[Tuple[int, int, int, int]]] = None,
    config: Optional[Dict[str, Any]] = None,
) -> List[int]:
    """
    步骤 4：最终关键帧选择。
    逻辑（简化版但与论文思想一致）：
    1. 若主列表长度 >= N_kf，按时间等间隔从主列表中选 N_kf 个。
    2. 否则若备列表长度 >= N_kf，按时间等间隔从备列表中选 N_kf 个。
    3. 若两者都不足，则在全视频上均匀采样 N_kf 帧。
    """
    if N_kf <= 0:
        raise ValueError("N_kf 必须为正整数")

    primary_list = sorted(set(primary_list))
    aux_list = sorted(set(aux_list))

    def _uniform_pick(indices: List[int], k: int) -> List[int]:
        if not indices:
            return []
        if k >= len(indices):
            return indices
        if k <= 1:
            return [indices[len(indices) // 2]]
        step = float(len(indices) - 1) / float(k - 1)
        pos = [int(round(i * step)) for i in range(k)]
        return sorted({indices[p] for p in pos})

    if len(primary_list) >= N_kf:
        return _uniform_pick(primary_list, N_kf)
    if len(aux_list) >= N_kf:
        return _uniform_pick(aux_list, N_kf)

    # 候选列表都不足时，从全局均匀采样
    if num_frames <= 0:
        return []
    if N_kf >= num_frames:
        return list(range(num_frames))
    if N_kf <= 1:
        return [0]
    step = float(num_frames - 1) / float(N_kf - 1)
    pos = [int(round(i * step)) for i in range(N_kf)]
    return sorted({p for p in pos})


def extract_keyframes_ucf101(
    video_path: str,
    N_kf: Optional[int] = None,
    output_dir: Optional[str] = None,
    save_features: bool = False,
    config: Optional[Dict[str, Any]] = None,
    feature_extractor: Optional[Any] = None,
    input_mode: str = "template",
) -> Tuple[np.ndarray, List[str], Optional[Tuple[np.ndarray, np.ndarray]]]:
    """
    主入口：UCF-101 关键帧提取 + 可选 VGG 特征保存。

    input_mode:
      - "template": 动作模板方法（默认）
      - "oftemplate": 光流动态模板（ Farneback + ROI 方向直方图，见 extract_keyframes_oftemplate.py）
      - "full"    : 全视频均匀抽 N_kf 帧
      - "random"  : 在全视频帧中随机抽 N_kf 帧
      - "tsn"     : TSN 风格：全视频均分 3 段，每段按固定配额均匀采样
    """
    import random as _random

    cfg = _get_config(config)
    kcfg = _get_keyframe_cfg(cfg)
    if N_kf is None:
        N_kf = int(kcfg.get("default_N_kf", 20))
    vcfg = _get_video_cfg(cfg)
    target_h = int(vcfg.get("target_height", 240))
    target_w = int(vcfg.get("target_width", 360))

    frames = read_ucf101_video(video_path, cfg)
    n_frames = len(frames)
    if n_frames == 0:
        keyframes_np = np.empty((0, target_h, target_w, 3), dtype=np.uint8)
        return keyframes_np, [], (None, None)

    mode = (input_mode or "template").lower()

    if mode == "template":
        template, template_box = select_action_template(frames[0], frames[1], cfg)
        rois = locate_rois_for_video(frames, template, template_box, cfg)
        primary_list, aux_list = extract_candidate_frames(frames, rois, cfg)
        key_indices = select_final_keyframe_indices(
            n_frames, primary_list, aux_list, N_kf, template_box, rois, cfg
        )
    elif mode == "full":
        # 全视频均匀采样 N_kf 帧
        if N_kf >= n_frames:
            key_indices = list(range(n_frames))
        elif N_kf <= 1:
            key_indices = [0]
        else:
            key_indices = [
                int(i * (n_frames - 1) / (N_kf - 1)) for i in range(N_kf)
            ]
    elif mode == "random":
        indices = list(range(n_frames))
        if N_kf >= n_frames:
            key_indices = indices
        else:
            key_indices = sorted(_random.sample(indices, N_kf))
    elif mode == "oftemplate":
        # Optical-Flow-guided Template（独立实现于 extract_keyframes_oftemplate.py）
        from extract_keyframes_oftemplate import compute_oftemplate_keyframe_indices

        key_indices = compute_oftemplate_keyframe_indices(
            frames,
            N_kf,
            cfg,
            rng=None,
        )
    elif mode == "tsn":
        # TSN-style: 将视频均分为 3 段，每段按配额均匀采样，最终总数约为 N_kf
        if N_kf >= n_frames:
            key_indices = list(range(n_frames))
        elif N_kf <= 1:
            key_indices = [0]
        else:
            n_seg = 3
            q, r = divmod(int(N_kf), n_seg)
            # 例如 N_kf=5 -> [2,2,1], N_kf=10 -> [4,3,3], N_kf=20 -> [7,7,6]
            per_seg = [q + (1 if i < r else 0) for i in range(n_seg)]
            key_indices = []
            edges = np.linspace(0, n_frames, n_seg + 1).astype(np.int64)
            for s in range(n_seg):
                k = per_seg[s]
                if k <= 0:
                    continue
                start = int(edges[s])
                end = int(edges[s + 1]) - 1
                if end < start:
                    end = start
                seg_len = end - start + 1
                if seg_len <= 0:
                    continue
                if k >= seg_len:
                    picks = list(range(start, end + 1))
                elif k == 1:
                    picks = [int((start + end) // 2)]
                else:
                    picks = [int(round(start + i * (seg_len - 1) / (k - 1))) for i in range(k)]
                key_indices.extend(picks)
            key_indices = sorted(set(max(0, min(n_frames - 1, int(i))) for i in key_indices))
            # 去重后数量可能不足，补齐到 N_kf
            if len(key_indices) < N_kf:
                missing = int(N_kf - len(key_indices))
                remain = [i for i in range(n_frames) if i not in set(key_indices)]
                if missing > 0 and remain:
                    # 全局均匀补充，尽量不破坏 TSN 时间分布
                    if missing >= len(remain):
                        key_indices.extend(remain)
                    else:
                        step = float(len(remain) - 1) / float(max(1, missing - 1))
                        key_indices.extend([remain[int(round(i * step))] for i in range(missing)])
                key_indices = sorted(set(key_indices))
    else:
        raise ValueError(
            "input_mode 必须是 template/full/random/tsn/oftemplate，当前: {}".format(input_mode)
        )

    keyframes = [frames[i].copy() for i in key_indices]
    keyframes_np = (
        np.stack(keyframes, axis=0)
        if keyframes
        else np.empty((0, target_h, target_w, 3), dtype=np.uint8)
    )

    if output_dir is None:
        base_dir = os.path.dirname(os.path.abspath(video_path))
        base_name = os.path.splitext(os.path.basename(video_path))[0]
        output_dir = os.path.join(base_dir, "{}_keyframes".format(base_name))
    os.makedirs(output_dir, exist_ok=True)

    saved_paths: List[str] = []
    for i, (idx, frame) in enumerate(zip(key_indices, keyframes)):
        name = "keyframe_{:03d}_orig_{:05d}.jpg".format(i, idx)
        path = os.path.join(output_dir, name)
        cv2.imwrite(path, frame)
        saved_paths.append(path)

    feat_convlstm, feat_lstm = None, None
    if save_features and keyframes_np.size > 0 and feature_extractor is not None:
        feat_convlstm, feat_lstm = feature_extractor(keyframes_np, config=cfg)

    return keyframes_np, saved_paths, (feat_convlstm, feat_lstm)


__all__ = [
    "read_ucf101_video",
    "select_action_template",
    "locate_rois_for_video",
    "compute_ssim_roi_paper",
    "extract_candidate_frames",
    "select_final_keyframe_indices",
    "extract_keyframes_ucf101",
]

