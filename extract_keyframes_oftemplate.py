# -*- coding: utf-8 -*-
"""
OFtemplate（Optical-Flow-guided Template）
动态运动模板关键帧：Farneback 稠密光流 + EMA 平滑 + Top-K 网格 ROI +
ROI 内方向直方图相似度 + 主/辅阈值筛选 + 时间排斥窗口。
最终关键帧采用「分段 OFtemplate」：按时间均匀分段，每段内独立用主/辅候选 +
_pick_with_exclusion，再合并，以增强全局时间覆盖、减轻关键帧挤在前半段的问题。

输出索引约定与 ucf101_keyframe.extract_keyframes_ucf101(template) 一致，
供 batch_extract / prepare_feature_cache 复用同一目录与命名。
"""

from __future__ import annotations

import random
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np

try:
    from scipy.spatial.distance import cosine as scipy_cosine
except Exception:  # pragma: no cover
    scipy_cosine = None


def _farneback_cuda(prev_gray: np.ndarray, curr_gray: np.ndarray):
    """
    若本机 OpenCV 为 CUDA 编译版且 Farneback CUDA 可用，返回 (H,W,2) float32 flow；否则 None。
    pip 默认 wheel 通常无 cv2.cuda，将静默退回 CPU。
    """
    try:
        cuda_mod = getattr(cv2, "cuda", None)
        if cuda_mod is None:
            return None
        cnt = int(cuda_mod.getCudaEnabledDeviceCount())
        if cnt < 1:
            return None
        FB = getattr(cuda_mod, "FarnebackOpticalFlow", None)
        if FB is None:
            return None
        create = getattr(FB, "create", None)
        if create is None:
            return None
        alg = create(3, 0.5, False, 3, 5, 1.2, 0)
        GpuMat = getattr(cuda_mod, "GpuMat", None)
        if GpuMat is None:
            return None
        g0 = GpuMat()
        g1 = GpuMat()
        g0.upload(np.asarray(prev_gray, dtype=np.uint8))
        g1.upload(np.asarray(curr_gray, dtype=np.uint8))
        flow_g = alg.calc(g0, g1, None)
        out = flow_g.download()
        return np.asarray(out, dtype=np.float32)
    except Exception:
        return None


def _farneback_flow(prev_gray: np.ndarray, curr_gray: np.ndarray, try_cuda: bool) -> np.ndarray:
    if try_cuda:
        fc = _farneback_cuda(prev_gray, curr_gray)
        if fc is not None:
            return fc
    return cv2.calcOpticalFlowFarneback(
        prev_gray,
        curr_gray,
        None,
        0.5,
        3,
        15,
        3,
        5,
        1.2,
        0,
    )


_RAFT_CACHE: Dict[str, Any] = {}
_RAFT_WARNED_CPU_FALLBACK = False


def _resolve_torch_device(pref: str):
    import torch

    p = (pref or "cuda").lower().strip()
    if p == "cpu":
        return torch.device("cpu")
    if torch.cuda.is_available():
        return torch.device(p if p.startswith("cuda") else "cuda")
    return torch.device("cpu")


def _get_raft_model(device):
    """懒加载 torchvision RAFT-small（GPU 稠密光流，无需 OpenCV-CUDA 编译）。"""
    import torch
    from torchvision.models.optical_flow import raft_small, Raft_Small_Weights

    key = str(device)
    if _RAFT_CACHE.get("key") != key or _RAFT_CACHE.get("model") is None:
        w = Raft_Small_Weights.DEFAULT
        m = raft_small(weights=w).eval().to(device)
        tr = w.transforms()
        _RAFT_CACHE["key"] = key
        _RAFT_CACHE["model"] = m
        _RAFT_CACHE["transforms"] = tr
        _RAFT_CACHE["device"] = device
    return _RAFT_CACHE["model"], _RAFT_CACHE["transforms"]


def _raft_pair_mag_ang(
    frame_bgr_prev: np.ndarray,
    frame_bgr_curr: np.ndarray,
    device_pref: str,
) -> Tuple[np.ndarray, np.ndarray]:
    """RAFT 估计稠密光流，返回与 Farneback 相同语义的 mag / ang（numpy float32）。"""
    import torch

    device = _resolve_torch_device(device_pref)
    global _RAFT_WARNED_CPU_FALLBACK
    if device.type == "cpu" and device_pref.lower().startswith("cuda"):
        if not _RAFT_WARNED_CPU_FALLBACK:
            print(
                "[OFtemplate/raft_torch] torch.cuda 不可用，RAFT 退回到 CPU（较慢）。",
                flush=True,
            )
            _RAFT_WARNED_CPU_FALLBACK = True

    model, tr = _get_raft_model(device)
    rgb1 = cv2.cvtColor(frame_bgr_prev, cv2.COLOR_BGR2RGB)
    rgb2 = cv2.cvtColor(frame_bgr_curr, cv2.COLOR_BGR2RGB)
    t1 = torch.from_numpy(rgb1).permute(2, 0, 1).contiguous()
    t2 = torch.from_numpy(rgb2).permute(2, 0, 1).contiguous()
    i1, i2 = tr(t1, t2)
    i1 = i1.unsqueeze(0).to(device)
    i2 = i2.unsqueeze(0).to(device)
    with torch.no_grad():
        flows = model(i1, i2)
    f = flows[-1][0].cpu().numpy().astype(np.float32)
    fx, fy = f[0], f[1]
    mag, ang = cv2.cartToPolar(fx, fy)
    return mag.astype(np.float32), ang.astype(np.float32)


def _get_oftemplate_cfg(cfg: Optional[Dict[str, Any]]) -> Dict[str, Any]:
    base = (cfg or {}).get("oftemplate") or {}
    return dict(base)


def _histogram_roi(
    motion_mag: np.ndarray,
    ang: np.ndarray,
    roi_mask: np.ndarray,
    n_bins: int,
) -> np.ndarray:
    """方向直方图，幅值加权；只统计 ROI 内像素。"""
    mag = np.asarray(motion_mag, dtype=np.float64)
    ang = np.asarray(ang, dtype=np.float64)
    mask = np.asarray(roi_mask, dtype=bool) & (mag > 1e-8)
    hist = np.zeros(n_bins, dtype=np.float64)
    if not np.any(mask):
        return hist
    twopi = 2.0 * np.pi
    ang_wrapped = np.mod(ang, twopi)
    bin_idx = np.minimum((ang_wrapped / twopi * n_bins).astype(np.int64), n_bins - 1)
    mflat = mag[mask]
    iflat = bin_idx[mask]
    np.add.at(hist, iflat, mflat.astype(np.float64))
    return hist


def _cosine_similarity_hist(h1: np.ndarray, h2: np.ndarray) -> float:
    """余弦相似度 [0,1]；用于与阈值的语义一致（高=模式相近）。"""
    a = np.asarray(h1, dtype=np.float64).ravel()
    b = np.asarray(h2, dtype=np.float64).ravel()
    na = np.linalg.norm(a)
    nb = np.linalg.norm(b)
    if na < 1e-12 or nb < 1e-12:
        return 0.0
    return float(np.clip(np.dot(a, b) / (na * nb), 0.0, 1.0))


def _similarity_pair(h1: np.ndarray, h2: np.ndarray) -> float:
    if scipy_cosine is not None:
        d = float(scipy_cosine(np.maximum(h1, 1e-12), np.maximum(h2, 1e-12)))
        return float(np.clip(1.0 - d, 0.0, 1.0))
    return _cosine_similarity_hist(h1, h2)


def _topk_motion_roi_mask(motion_smooth: np.ndarray, grid_g: int, topk_cells: int) -> np.ndarray:
    """将 motion_smooth 划为 G×G 网格，取能量最高的 Top-K 格并并为 ROI bool mask。"""
    h, w = motion_smooth.shape[:2]
    gh = max(1, h // grid_g)
    gw = max(1, w // grid_g)
    energies: List[Tuple[float, int, int]] = []
    for gi in range(grid_g):
        for gj in range(grid_g):
            y0 = min(gi * gh, h - 1)
            y1 = min((gi + 1) * gh, h)
            x0 = min(gj * gw, w - 1)
            x1 = min((gj + 1) * gw, w)
            if y1 <= y0 or x1 <= x0:
                continue
            e = float(np.sum(motion_smooth[y0:y1, x0:x1]))
            energies.append((e, gi, gj))
    energies.sort(key=lambda t: t[0], reverse=True)
    topk_cells = max(1, min(topk_cells, len(energies)))
    mask = np.zeros((h, w), dtype=bool)
    for _, gi, gj in energies[:topk_cells]:
        y0 = min(gi * gh, h - 1)
        y1 = min((gi + 1) * gh, h)
        x0 = min(gj * gw, w - 1)
        x1 = min((gj + 1) * gw, w)
        mask[y0:y1, x0:x1] = True
    return mask


def _uniform_pick(indices: List[int], k: int) -> List[int]:
    if not indices:
        return []
    indices = sorted(set(indices))
    if k >= len(indices):
        return indices
    if k <= 1:
        return [indices[len(indices) // 2]]
    step = float(len(indices) - 1) / float(k - 1)
    pos = [int(round(i * step)) for i in range(k)]
    return sorted({indices[p] for p in pos})


def _pick_with_exclusion(
    primary: List[int],
    aux: List[int],
    num_frames: int,
    n_kf: int,
    delta: int,
    idx_lo: int = 0,
    idx_hi: Optional[int] = None,
) -> List[int]:
    """
    先主后辅，贪心满足时间排斥窗口；不足时在 [idx_lo, idx_hi) 内均匀补齐（默认整段视频）。
    """
    if idx_hi is None:
        idx_hi = num_frames
    idx_lo = max(0, int(idx_lo))
    idx_hi = min(int(idx_hi), int(num_frames))
    if idx_lo >= idx_hi or n_kf <= 0:
        return []

    chosen: List[int] = []

    def can_take(idx: int) -> bool:
        return all(abs(idx - c) > delta for c in chosen)

    for idx in sorted(primary):
        if len(chosen) >= n_kf:
            break
        if not (idx_lo <= idx < idx_hi):
            continue
        if can_take(idx):
            chosen.append(idx)

    for idx in sorted(aux):
        if len(chosen) >= n_kf:
            break
        if not (idx_lo <= idx < idx_hi):
            continue
        if idx in chosen:
            continue
        if can_take(idx):
            chosen.append(idx)

    if len(chosen) >= n_kf:
        return _uniform_pick(sorted(chosen), n_kf)

    need = n_kf - len(chosen)
    forbidden = set()
    for c in chosen:
        for d in range(-delta, delta + 1):
            j = c + d
            if 0 <= j < num_frames:
                forbidden.add(j)

    pool = [
        i
        for i in range(idx_lo, idx_hi)
        if i not in forbidden and i not in chosen
    ]
    if need > 0 and pool:
        picks = _uniform_pick(pool, min(need, len(pool)))
        for p in picks:
            if len(chosen) >= n_kf:
                break
            if p not in chosen:
                chosen.append(p)

    if len(chosen) < n_kf:
        rest = [i for i in range(idx_lo, idx_hi) if i not in chosen]
        for idx in sorted(rest):
            if len(chosen) >= n_kf:
                break
            chosen.append(idx)

    chosen = sorted(set(chosen))
    if len(chosen) <= n_kf:
        return chosen
    return _uniform_pick(chosen, n_kf)


def _default_segment_num(n_kf: int) -> int:
    """与约定一致：kf5→2 段，kf10→3 段，kf20→4 段；上限 4。"""
    if n_kf <= 0:
        return 1
    return min(4, max(1, n_kf // 5 + 1))


def _segment_time_edges(n_frames: int, segment_num: int) -> List[int]:
    """均匀时间边界，长度 S+1；第 s 段帧下标为 [edges[s], edges[s+1])。"""
    s = max(1, int(segment_num))
    edges = [int(i * n_frames / s) for i in range(s + 1)]
    edges[-1] = n_frames
    return edges


def _select_key_indices_segmented_oftemplate(
    primary_cands: List[int],
    aux_cands: List[int],
    n_frames: int,
    n_kf: int,
    delta: int,
    segment_num: int,
) -> List[int]:
    """
    分段 OFtemplate：每段内仅用本段主/辅候选 + _pick_with_exclusion（索引限制在本段）；
    段内不足则本段均匀补；合并去重后再做全局截断；仍不足则只在各段内轮询补帧（不向其他段借）。
    """
    s = max(1, min(int(segment_num), n_kf, n_frames))
    edges = _segment_time_edges(n_frames, s)
    base, rem = divmod(int(n_kf), s)
    merged: List[int] = []

    for seg in range(s):
        lo = edges[seg]
        hi = edges[seg + 1]
        n_seg = base + (1 if seg < rem else 0)
        if n_seg <= 0 or lo >= hi:
            continue
        prim = [i for i in primary_cands if lo <= i < hi]
        auxs = [i for i in aux_cands if lo <= i < hi]
        picked = _pick_with_exclusion(
            prim,
            auxs,
            n_frames,
            n_seg,
            delta,
            idx_lo=lo,
            idx_hi=hi,
        )
        if len(picked) < n_seg:
            cand_pool = [i for i in range(lo, hi) if i not in picked]
            if cand_pool:
                extra = _uniform_pick(cand_pool, n_seg - len(picked))
                for e in extra:
                    if e not in picked:
                        picked.append(e)
                picked = sorted(set(picked))
            for i in range(lo, hi):
                if len(picked) >= n_seg:
                    break
                if i not in picked:
                    picked.append(i)
            picked = sorted(picked)
        merged.extend(picked)

    merged = sorted(set(merged))
    if len(merged) > n_kf:
        return _uniform_pick(merged, n_kf)

    guard = 0
    while len(merged) < n_kf and guard < n_frames * s + 10:
        guard += 1
        progressed = False
        for seg in range(s):
            if len(merged) >= n_kf:
                break
            lo, hi = edges[seg], edges[seg + 1]
            if lo >= hi:
                continue
            pool = [i for i in range(lo, hi) if i not in merged]
            if not pool:
                continue
            merged.append(pool[len(pool) // 2])
            merged = sorted(set(merged))
            progressed = True
        if not progressed:
            break

    if len(merged) > n_kf:
        merged = _uniform_pick(sorted(merged), n_kf)
    return sorted(merged)


def compute_oftemplate_keyframe_indices(
    frames_bgr: List[np.ndarray],
    n_kf: int,
    config: Optional[Dict[str, Any]] = None,
    rng: Optional[random.Random] = None,
) -> List[int]:
    """
    输入：read_ucf101_video 得到的 BGR 帧列表。
    输出：关键帧下标（与 template 模式相同的帧序号语义）。
    """
    ocfg = _get_oftemplate_cfg(config)
    alpha = float(ocfg.get("ema_alpha", 0.7))
    grid_g = int(ocfg.get("grid_g", 8))
    topk_min = int(ocfg.get("topk_roi_min", 2))
    topk_max = int(ocfg.get("topk_roi_max", 3))
    n_dir_bins = int(ocfg.get("direction_bins", 8))
    thr_primary = float(ocfg.get("sim_threshold_primary", 0.70))
    thr_aux = float(ocfg.get("sim_threshold_aux", 0.85))
    flow_backend = str(ocfg.get("flow_backend", "farneback")).lower().strip()
    raft_device = str(ocfg.get("raft_device", "cuda")).strip()
    try_cuda_flow = bool(ocfg.get("use_opencv_cuda", False)) and flow_backend in (
        "farneback",
        "",
    )

    rng = rng or random.Random()

    n_frames = len(frames_bgr)
    if n_kf <= 0:
        raise ValueError("N_kf 必须为正整数")
    if n_frames == 0:
        return []
    if n_frames == 1:
        return [0]

    motion_smooth: Optional[np.ndarray] = None
    hists: List[np.ndarray] = []

    for t in range(n_frames - 1):
        if flow_backend == "raft_torch":
            mag, ang = _raft_pair_mag_ang(
                frames_bgr[t],
                frames_bgr[t + 1],
                raft_device,
            )
        elif flow_backend in ("farneback", ""):
            prev_gray = cv2.cvtColor(frames_bgr[t], cv2.COLOR_BGR2GRAY)
            curr_gray = cv2.cvtColor(frames_bgr[t + 1], cv2.COLOR_BGR2GRAY)
            flow = _farneback_flow(prev_gray, curr_gray, try_cuda_flow)
            mag, ang = cv2.cartToPolar(flow[..., 0], flow[..., 1])
            mag = mag.astype(np.float32)
        else:
            raise ValueError(
                "oftemplate.flow_backend 应为 farneback / raft_torch，当前: {}".format(
                    flow_backend
                )
            )
        if motion_smooth is None:
            motion_smooth = mag.copy()
        else:
            motion_smooth = alpha * motion_smooth + (1.0 - alpha) * mag

        topk_cells = rng.randint(topk_min, topk_max) if topk_max > topk_min else topk_min
        roi_mask = _topk_motion_roi_mask(motion_smooth, grid_g=grid_g, topk_cells=topk_cells)
        hist = _histogram_roi(motion_smooth, ang, roi_mask, n_dir_bins)
        hists.append(hist)

    if len(hists) < 2:
        if n_frames <= n_kf:
            return list(range(n_frames))
        step = float(n_frames - 1) / float(n_kf - 1)
        return sorted({int(round(i * step)) for i in range(n_kf)})

    sims: List[float] = []
    for i in range(len(hists) - 1):
        sims.append(_similarity_pair(hists[i], hists[i + 1]))

    primary_cands: List[int] = []
    aux_cands: List[int] = []
    for k, sim in enumerate(sims):
        frame_idx = k + 1
        if sim < thr_primary:
            primary_cands.append(frame_idx)
        elif sim < thr_aux:
            aux_cands.append(frame_idx)

    delta = max(1, (n_frames // max(n_kf, 1)) // 2)

    if not primary_cands and not aux_cands:
        if n_frames <= n_kf:
            return list(range(n_frames))
        step = float(n_frames - 1) / float(n_kf - 1)
        return sorted({int(round(i * step)) for i in range(n_kf)})

    use_seg = bool(ocfg.get("segmented_oftemplate", True))
    sn_raw = ocfg.get("segment_num", None)
    if sn_raw is None or str(sn_raw).strip().lower() in ("null", "none", ""):
        segment_num = _default_segment_num(n_kf)
    else:
        segment_num = max(1, int(sn_raw))

    if use_seg:
        key_indices = _select_key_indices_segmented_oftemplate(
            primary_cands,
            aux_cands,
            n_frames,
            n_kf,
            delta,
            segment_num,
        )
    else:
        key_indices = _pick_with_exclusion(
            primary_cands,
            aux_cands,
            n_frames,
            n_kf,
            delta,
        )

        if len(key_indices) < n_kf:
            pool = list(range(n_frames))
            extra = _uniform_pick(
                [p for p in pool if p not in key_indices],
                n_kf - len(key_indices),
            )
            key_indices.extend(extra)
            key_indices = sorted(set(key_indices))

        if len(key_indices) > n_kf:
            key_indices = _uniform_pick(sorted(key_indices), n_kf)

    return sorted(key_indices)


__all__ = ["compute_oftemplate_keyframe_indices"]
