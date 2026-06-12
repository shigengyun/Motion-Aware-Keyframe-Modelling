# -*- coding: utf-8 -*-
"""
UCF101 四类：基于 **fullvideo 特征序列** 的 motion curve 自动 phase 切分，并与 dismantling4-style 合成逻辑对齐。

要点
----
- **phase boundary 仅由 fullvideo_feature_dir 下的 (T,D) 序列计算**，不读取 template/uniform/random/tsn 特征，
  保证与抽帧/压缩方法公平可比。
- 同一物理视频在 train/test 下与 `feature_dir` 中的相对路径一致时，所有方法共享同一套
  `phase_s1_fv / phase_s2_fv`（及 ratio）；若 `feature_dir` 为关键帧序列，则按时间比例将 fullvideo 上的
  phase 标签 **重采样** 到当前样本长度，再与 X 同步 pad/truncate。
- **路径对齐**：fullvideo 常为 `类名/v_xxx_full_dinov2_lstm.npy`，关键帧常为 `类名/v_xxx/v_xxx_lstm.npy`。
  二者用 `phase_match_key(rel)` 规范为 `类名/v_xxx` 再索引，避免误报「无对应 fullvideo phase」。
- 输出：`X_*.npy`, `y_*.npy`, `meta_*.npy`, **`phase_labels_*.npy`**（与 X 对齐的 (N,max_len)，padding 为 -1），
  以及 **`motion_phase_manifest.jsonl`**（每行一条 fullvideo 视频的诊断信息，便于复查）。

设计动机（简述）
----------------
- Motion peak 对应表征空间中相邻帧突变，常对应动作阶段/状态切换；用其作 boundary 比等长三分更接近
  「流程结构」，利于后续 phase-aware 异常生成与可解释评估。
- 边界只依赖 fullvideo 轨迹，与下游用何种关键帧子采样无关，故不会 **偏向** 某一种抽帧方法。
"""

from __future__ import annotations

import argparse
import json
import os
import random
from collections import defaultdict
from typing import Any, Dict, List, Literal, Optional, Tuple

import numpy as np

TARGET_CLASSES_UCF101 = frozenset(
    {"Hammering", "CuttingInKitchen", "Mixing", "MoppingFloor"}
)

META_NORMAL = "Normal"
META_EARLY = "Early"
META_TRANSITION_CORRUPT = "TransitionCorrupt"
META_DURATION_ANOMALY = "DurationAnomaly"
META_MISSING = "Missing"
# 保留常量供旧脚本 / 外部引用（已不再生成整段 shuffle）
META_SHUFFLE = "Shuffle"


# ---------------------------------------------------------------------------
# STEP 1–4：motion curve → boundaries → phase_labels（仅 fullvideo 特征）
# ---------------------------------------------------------------------------


def compute_motion_curve(
    feat: np.ndarray,
    dist: Literal["cosine", "l2"] = "cosine",
) -> np.ndarray:
    """
    transition-aware motion curve

    不再使用：
        frame-to-frame distance

    而是：

        short-term motion trend difference

    这样：
    - 能抑制局部高频动作
    - 更容易找到真正 phase transition
    - 对 template sampling 更有利
    """

    x = np.asarray(
        feat,
        dtype=np.float32
    )

    if x.ndim != 2 or x.shape[0] < 5:
        return np.zeros((0,), dtype=np.float32)

    T = x.shape[0]

    curves = []

    # ==========================================
    # 使用局部窗口趋势
    # ==========================================

    for t in range(2, T - 2):

        prev_seg = x[t - 2:t]
        next_seg = x[t:t + 2]

        prev_feat = prev_seg.mean(axis=0)
        next_feat = next_seg.mean(axis=0)

        if dist == "l2":

            d = np.linalg.norm(
                next_feat - prev_feat
            )

        else:

            na = np.linalg.norm(prev_feat) + 1e-8
            nb = np.linalg.norm(next_feat) + 1e-8

            cos = np.sum(
                (prev_feat / na) *
                (next_feat / nb)
            )

            cos = np.clip(
                cos,
                -1.0,
                1.0
            )

            d = 1.0 - cos

        curves.append(float(d))

    curves = np.asarray(
        curves,
        dtype=np.float32
    )

    # pad 回原长度
    if len(curves) > 0:

        curves = np.concatenate([
            np.repeat(curves[0], 2),
            curves,
            np.repeat(curves[-1], 2),
        ])

    return curves.astype(np.float32)


def smooth_curve(curve: np.ndarray, window: int = 5) -> np.ndarray:
    """Moving average；window 为奇数更自然；长度 < window 时原样返回。"""
    c = np.asarray(curve, dtype=np.float32).ravel()
    if c.size == 0:
        return c
    w = int(max(1, window))
    if w % 2 == 0:
        w += 1
    if c.size < w:
        return c.copy()
    pad = w // 2
    pad_l = np.repeat(c[0:1], pad)
    pad_r = np.repeat(c[-1:], pad)
    cc = np.concatenate([pad_l, c, pad_r])
    ker = np.ones(w, dtype=np.float32) / float(w)
    out = np.convolve(cc, ker, mode="valid")
    return out.astype(np.float32)


def _local_maxima_indices(y: np.ndarray) -> List[int]:
    y = np.asarray(y, dtype=np.float32).ravel()
    if y.size < 3:
        return []
    out: List[int] = []
    for i in range(1, len(y) - 1):
        if y[i] >= y[i - 1] and y[i] >= y[i + 1] and (y[i] > y[i - 1] or y[i] > y[i + 1]):
            out.append(i)
    return out


def _fallback_boundaries(T: int, min_phase_len: int) -> Tuple[int, int]:
    """等分三段 fallback；保证最小段长（若 T 太小则尽力）。"""
    if T < 3:
        return 1, max(1, T - 1)
    lo = int(max(1, min_phase_len))
    hi = int(max(lo + 1, T - min_phase_len))
    if hi <= lo + min_phase_len:
        s1 = max(1, T // 3)
        s2 = max(s1 + 1, (2 * T) // 3)
        s2 = min(s2, T - 1)
        if s2 <= s1:
            s2 = min(T - 1, s1 + 1)
        return s1, s2
    s1 = max(lo, T // 3)
    s2 = min(T - lo, (2 * T) // 3)
    if s2 - s1 < min_phase_len:
        s1 = lo
        s2 = min(T - lo, s1 + min_phase_len)
    return s1, s2


def find_phase_boundaries(
    smoothed: np.ndarray,
    T_frames: int,
    *,
    min_phase_len: int,
    margin: int,
    min_peak_distance: int,
) -> Tuple[int, int, Tuple[int, int]]:
    """
    在平滑后的 motion curve（长度 T_frames-1）上选 **两个最高且满足间隔/边距** 的峰，
    对应帧级切分点 s1,s2（phase1 起点、phase2 起点），0<=s1<s2<=T_frames-1。

    返回: (s1, s2, (p1, p2)) 其中 p1,p2 为 motion 索引上的峰位（用于可视化/落盘）。
    """
    L = int(T_frames) - 1
    if L < 2 or smoothed.size != L:
        s1, s2 = _fallback_boundaries(T_frames, min_phase_len)
        return s1, s2, (max(0, s1 - 1), max(0, s2 - 1))

    y = np.asarray(smoothed, dtype=np.float32).ravel()
    peaks = _local_maxima_indices(y)
    margin = int(max(0, margin))
    min_peak_distance = int(max(1, min_peak_distance))
    min_phase_len = int(max(1, min_phase_len))

    peaks = [p for p in peaks if margin <= p < L - margin]
    peaks.sort(key=lambda p: float(y[p]), reverse=True)

    def ok_pair(p1: int, p2: int) -> bool:
        if p1 == p2:
            return False
        if p1 > p2:
            p1, p2 = p2, p1
        s1, s2 = p1 + 1, p2 + 1
        if s1 < min_phase_len or (s2 - s1) < min_phase_len or (T_frames - s2) < min_phase_len:
            return False
        if (p2 - p1) < min_peak_distance:
            return False
        return True

    best: Optional[Tuple[float, int, int]] = None
    cand = peaks[: min(40, len(peaks))]
    for i in range(len(cand)):
        for j in range(i + 1, len(cand)):
            p1, p2 = cand[i], cand[j]
            if not ok_pair(p1, p2):
                continue
            a, b = (p1, p2) if p1 < p2 else (p2, p1)
            score = float(y[a]) + float(y[b])
            if best is None or score > best[0]:
                best = (score, a, b)

    if best is None:
        s1, s2 = _fallback_boundaries(T_frames, min_phase_len)
        return s1, s2, (max(0, s1 - 1), max(0, s2 - 1))

    _, p1, p2 = best
    if p1 > p2:
        p1, p2 = p2, p1
    s1, s2 = p1 + 1, p2 + 1
    return s1, s2, (p1, p2)


def build_phase_labels(T: int, s1: int, s2: int) -> np.ndarray:
    """shape (T,), 取值 0/1/2；要求 0 < s1 < s2 < T（否则由调用方保证）。"""
    T = int(T)
    out = np.zeros(T, dtype=np.int64)
    s1 = int(np.clip(s1, 1, T - 2))
    s2 = int(np.clip(s2, s1 + 1, T - 1))
    out[s1:s2] = 1
    out[s2:] = 2
    return out

def jitter_normal_phase_labels(
    pl: np.ndarray,
    rng: random.Random
):
    """
    normal 也做轻微 boundary jitter。

    防止：
    boundary 本身成为标签。
    """

    p = np.asarray(pl).copy()

    L = len(p)

    if L < 8:
        return p

    s1, s2 = _phase_split_bounds(p, L)

    shift1 = rng.randint(-1, 1)
    shift2 = rng.randint(-1, 1)

    s1_new = np.clip(s1 + shift1, 1, s2 - 2)
    s2_new = np.clip(s2 + shift2, s1_new + 1, L - 1)

    return build_phase_labels(
        L,
        s1_new,
        s2_new
    )


def resample_phase_labels(phase_full: np.ndarray, target_len: int) -> np.ndarray:
    """按时间比例将 fullvideo 相位标签映射到 target_len。"""
    Tf = int(len(phase_full))
    L = int(target_len)
    if L <= 0:
        return np.zeros((0,), dtype=np.int64)
    if Tf <= 0:
        return np.zeros((L,), dtype=np.int64)
    if L == Tf:
        return phase_full.astype(np.int64).copy()
    out = np.empty(L, dtype=np.int64)
    for t in range(L):
        fi = int(np.round((t / max(L - 1, 1)) * (Tf - 1)))
        fi = int(np.clip(fi, 0, Tf - 1))
        out[t] = int(phase_full[fi])
    return out


def pad_or_truncate_phase(phase_1d: np.ndarray, max_len: int) -> np.ndarray:
    """与 X 的 pad 策略对齐：过长截断，过短尾部补 -1（与噪声 pad 对应，训练可用 ignore_index）。"""
    p = np.asarray(phase_1d, dtype=np.int64).ravel()
    if len(p) > max_len:
        return p[:max_len].copy()
    if len(p) == max_len:
        return p.copy()
    tail = np.full(max_len - len(p), -1, dtype=np.int64)
    return np.concatenate([p, tail], axis=0)


# ---------------------------------------------------------------------------
# Phase-level abnormal（流程级 Shuffle / Missing；替代局部 feature 扰动）
# ---------------------------------------------------------------------------


def _phase_split_bounds(pl: np.ndarray, L: int) -> Tuple[int, int]:
    """由逐帧 phase 标签得到与 build_phase_labels 一致的两分界索引 s1,s2。"""
    pl = np.asarray(pl[:L], dtype=np.int64)
    if L < 3:
        return max(1, L // 3), max(2, min(L - 1, (2 * L) // 3))
    if np.any(pl >= 1):
        s1 = int(np.argmax(pl >= 1))
    else:
        s1 = L // 3
    if np.any(pl >= 2):
        s2 = int(np.argmax(pl >= 2))
    else:
        s2 = (2 * L) // 3
    s1 = int(np.clip(s1, 1, L - 2))
    s2 = int(np.clip(s2, s1 + 1, L - 1))
    return s1, s2


def extract_phase_segments(
    feat: np.ndarray, pl: np.ndarray
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """按 pl 将 feat 切成三段 phase 0/1/2（段内时间顺序不变）。"""
    L = int(len(feat))
    s1, s2 = _phase_split_bounds(pl, L)
    return feat[:s1].copy(), feat[s1:s2].copy(), feat[s2:].copy()


def build_transition_matrix_from_phase(pl: np.ndarray) -> np.ndarray:
    """
    workflow transition adjacency（3×3）：相邻帧若 phase 变化则对应 (a,b) 置 1。
    padding（<0）不参与累计。
    """
    p = np.asarray(pl).astype(np.int64)
    trans = np.zeros((3, 3), dtype=np.float32)
    for i in range(len(p) - 1):
        a = int(p[i])
        b = int(p[i + 1])
        if a < 0 or b < 0:
            continue
        if a != b:
            if 0 <= a <= 2 and 0 <= b <= 2:
                trans[a, b] = 1.0
    return trans


def transition_corruption_abnormal(
    feat: np.ndarray,
    pl: np.ndarray,
    rng: random.Random
):
    """
    boundary-local transition corruption

    不修改 phase label。

    仅在 boundary 附近：
    做局部时序错乱。

    这样 abnormal detection
    必须依赖：

    transition continuity
    """

    x = feat.astype(np.float32).copy()

    p = np.asarray(
        pl,
        dtype=np.int64
    ).copy()

    L = len(x)

    if L < 12:
        return trim_to_len_multiple_of_three(
            x,
            p
        )

    s1, s2 = _phase_split_bounds(
        p,
        L
    )

    boundary = rng.choice([s1, s2])

    # 只扰动 boundary 附近
    win = rng.randint(4, 8)

    lo = max(0, boundary - win)
    hi = min(L, boundary + win)

    seg_x = x[lo:hi].copy()

    if len(seg_x) < 4:
        return trim_to_len_multiple_of_three(
            x,
            p
        )

    # ==================================================
    # 局部 reorder
    # ==================================================

    idx = np.arange(len(seg_x))

    shuffle_strength = rng.uniform(
        0.2,
        0.45
    )

    move_n = max(
        2,
        int(len(idx) * shuffle_strength)
    )

    move_ids = rng.sample(
        list(idx),
        move_n
    )

    shuffled = move_ids.copy()

    rng.shuffle(shuffled)

    idx2 = idx.copy()

    for a, b in zip(move_ids, shuffled):
        idx2[a] = b

    seg_x = seg_x[idx2]

    # 写回
    x[lo:hi] = seg_x

    return trim_to_len_multiple_of_three(
        x,
        p
    )


def duration_anomaly_abnormal(
    feat: np.ndarray,
    pl: np.ndarray,
    rng: random.Random
):
    """
    轻微 duration anomaly。

    不再疯狂重复片段。

    只做：
    transition 附近轻微 stretch。
    """

    x = feat.astype(np.float32).copy()

    p = np.asarray(pl, dtype=np.int64).copy()

    L = len(x)

    if L < 10:
        return trim_to_len_multiple_of_three(x, p)

    s1, s2 = _phase_split_bounds(p, L)

    boundary = rng.choice([s1, s2])

    w = rng.randint(2, 4)

    lo = max(0, boundary - w)
    hi = min(L, boundary + w)

    seg_x = x[lo:hi].copy()
    seg_p = p[lo:hi].copy()

    repeat_ratio = rng.uniform(0.15, 0.35)

    repeat_n = max(1, int(len(seg_x) * repeat_ratio))

    idx = np.linspace(
        0,
        len(seg_x) - 1,
        repeat_n
    ).astype(np.int64)

    rep_x = seg_x[idx]
    rep_p = seg_p[idx]

    x_new = np.concatenate([
        x[:hi],
        rep_x,
        x[hi:]
    ], axis=0)

    p_new = np.concatenate([
        p[:hi],
        rep_p,
        p[hi:]
    ], axis=0)

    return trim_to_len_multiple_of_three(
        x_new,
        p_new
    )

def phase_missing_abnormal(
    feat: np.ndarray,
    pl: np.ndarray,
    rng: random.Random
):
    """
    soft missing。

    不删除整段 phase。

    仅删除 phase 内局部区域。
    """

    x = feat.astype(np.float32).copy()

    p = np.asarray(pl, dtype=np.int64).copy()

    L = len(x)

    if L < 10:
        return trim_to_len_multiple_of_three(x, p), 0

    phase_id = rng.randint(0, 2)

    idxs = np.where(p == phase_id)[0]

    if len(idxs) < 6:
        return trim_to_len_multiple_of_three(x, p), phase_id

    remove_ratio = rng.uniform(0.15, 0.3)

    remove_n = max(1, int(len(idxs) * remove_ratio))

    st = rng.randint(
        0,
        len(idxs) - remove_n
    )

    remove_idxs = idxs[st:st + remove_n]

    keep_mask = np.ones(L, dtype=bool)

    keep_mask[remove_idxs] = False

    x_new = x[keep_mask]
    p_new = p[keep_mask]

    x_new, p_new = trim_to_len_multiple_of_three(
        x_new,
        p_new
    )

    return x_new, p_new, phase_id


def early_stop_pair(
    feat: np.ndarray,
    pl: np.ndarray,
    rng: random.Random
):
    """
    Early stop:
    不再缩短长度，
    而是在中途停止后重复最后状态，
    避免 length leakage。
    """

    x = feat.astype(np.float32).copy()
    p = np.asarray(pl, dtype=np.int64).copy()

    L = len(x)

    if L < 6:
        return x, p

    ratio = rng.uniform(0.3, 0.7)

    stop_idx = max(3, int(round(L * ratio)))
    stop_idx = min(stop_idx, L - 1)

    last_feat = x[stop_idx - 1].copy()
    last_phase = p[stop_idx - 1].copy()

    for i in range(stop_idx, L):

        noise = np.random.normal(
            0,
            0.002,
            size=last_feat.shape
        ).astype(np.float32)

        x[i] = last_feat + noise
        p[i] = last_phase

    return x, p


def merge_meta_with_fv_fields(
    metas: List[dict], rels: List[str], phase_by_mk: Dict[str, Dict[str, Any]]
) -> List[dict]:
    """写入 fullvideo 上 s1/s2 等元信息；逐帧 phase 已由 build 阶段写入 phases 数组。"""
    out: List[dict] = []
    for m0, rel in zip(metas, rels):
        m = dict(m0)
        mk = phase_match_key(rel)
        inf = phase_by_mk.get(mk)
        m["phase_match_key"] = mk
        m["source_rel_path"] = rel
        if inf is None:
            m["phase_source"] = "missing_lookup"
            m["phase_s1_fv"] = None
            m["phase_s2_fv"] = None
            m["phase_boundary_ratio"] = None
            m["T_fullvideo"] = None
        else:
            T_fv = int(inf["T"])
            s1 = int(inf["s1"])
            s2 = int(inf["s2"])
            m["phase_source"] = "fullvideo_motion"
            m["phase_s1_fv"] = s1
            m["phase_s2_fv"] = s2
            m["phase_boundary_ratio"] = [
                float(s1) / max(T_fv, 1),
                float(s2) / max(T_fv, 1),
            ]
            m["T_fullvideo"] = T_fv
        out.append(m)
    return out


def build_samples_phase_abnormal(
    videos: Dict[str, np.ndarray],
    phase_by_mk: Dict[str, Dict[str, Any]],
    rng: random.Random,
    split_dir_for_rel: str,
) -> Tuple[
    List[np.ndarray],
    List[int],
    List[dict],
    List[str],
    List[np.ndarray],
    List[np.ndarray],
]:

    """
    SCI-style workflow semantic anomaly generation

    abnormal 不再是简单统计扰动，
    而是真正：
        workflow transition inconsistency
    """

    keys = list(videos.keys())

    xs: List[np.ndarray] = []
    ys: List[int] = []
    metas: List[dict] = []
    rels: List[str] = []
    phases: List[np.ndarray] = []
    transitions: List[np.ndarray] = []

    split_dir_for_rel = os.path.normpath(split_dir_for_rel)

    for vid in keys:

        feat = videos[vid]

        relk = _rel_key(vid, split_dir_for_rel)

        mk = phase_match_key(relk)

        inf = phase_by_mk.get(mk)

        pv = inf.get("phase_labels") if inf is not None else None

        # =====================================================
        # phase label
        # =====================================================

        if inf is None or pv is None or len(np.asarray(pv).ravel()) == 0:

            L = int(len(feat))

            s1, s2 = _fallback_boundaries(
                L,
                max(1, L // 8)
            )

            ph_L = build_phase_labels(L, s1, s2)

        else:

            ph_L = resample_phase_labels(
                np.asarray(pv, dtype=np.int64),
                len(feat)
            )

        ph_L = np.asarray(
            ph_L,
            dtype=np.int64
        ).ravel()

        if len(ph_L) != len(feat):

            ph_L = resample_phase_labels(
                ph_L,
                len(feat)
            )

        L = len(feat)

        # =====================================================
        # NORMAL
        # =====================================================

        normal_pl = ph_L.copy()

        if L >= 8:

            s1, s2 = _phase_split_bounds(
                normal_pl,
                L
            )

            shift1 = rng.randint(-1, 1)
            shift2 = rng.randint(-1, 1)

            s1_new = np.clip(
                s1 + shift1,
                1,
                s2 - 2
            )

            s2_new = np.clip(
                s2 + shift2,
                s1_new + 1,
                L - 1
            )

            normal_pl = build_phase_labels(
                L,
                s1_new,
                s2_new
            )

        xs.append(feat.copy())

        ys.append(0)

        metas.append({
            "type": META_NORMAL,
            "abnormal_gen": "none",
        })

        rels.append(relk)

        phases.append(normal_pl.copy())

        transitions.append(
            build_transition_matrix_from_phase(normal_pl)
        )

        ph_L = normal_pl

        # =====================================================
        # EARLY STOP
        # =====================================================

        fe, pe = early_stop_pair(
            feat,
            ph_L,
            rng
        )

        xs.append(fe)

        ys.append(1)

        metas.append({
            "type": META_EARLY,
            "abnormal_gen": "early",
        })

        rels.append(relk)

        phases.append(pe)

        transitions.append(build_transition_matrix_from_phase(pe))

        # =====================================================
        # TRANSITION HESITATION
        #
        # A -> A/B blend -> B
        #
        # 更真实的 transition abnormal
        # =====================================================

        xr = feat.astype(np.float32).copy()

        pr = ph_L.copy()

        if L >= 12:

            s1, s2 = _phase_split_bounds(
                pr,
                L
            )

            boundary = rng.choice([s1, s2])

            win = rng.randint(2, 4)

            lo = max(1, boundary - win)
            hi = min(L - 1, boundary + win)

            left = xr[lo:boundary]
            right = xr[boundary:hi]

            if len(left) > 0 and len(right) > 0:

                blend_len = min(len(left), len(right))

                alpha = np.linspace(
                    0.8,
                    0.2,
                    blend_len
                ).reshape(-1, 1)

                blend = (
                    alpha * left[:blend_len]
                    + (1 - alpha) * right[:blend_len]
                )

                xr[boundary:boundary + blend_len] = blend

        xr, pr = trim_to_len_multiple_of_three(
            xr,
            pr
        )

        xs.append(xr)

        ys.append(1)

        metas.append({
            "type": META_TRANSITION_CORRUPT,
            "abnormal_gen": "transition_hesitation",
        })

        rels.append(relk)

        phases.append(pr)

        transitions.append(
            build_transition_matrix_from_phase(pr)
        )

        # =====================================================
        # LOCAL BOUNDARY JITTER
        #
        # 边界附近局部重复
        # =====================================================

        xo = feat.astype(np.float32).copy()

        po = ph_L.copy()

        if L >= 15:

            s1, s2 = _phase_split_bounds(
                po,
                L
            )

            boundary = rng.choice([s1, s2])

            w = rng.randint(2, 5)

            lo = max(0, boundary - w)
            hi = min(L, boundary + w)

            seg_x = xo[lo:hi]
            seg_p = po[lo:hi]

            if len(seg_x) >= 4:

                rep_idx = np.linspace(
                    0,
                    len(seg_x) - 1,
                    len(seg_x) // 2
                ).astype(np.int64)

                rep_x = seg_x[rep_idx]
                rep_p = seg_p[rep_idx]

                xo = np.concatenate([
                    xo[:hi],
                    rep_x,
                    xo[hi:]
                ], axis=0)

                po = np.concatenate([
                    po[:hi],
                    rep_p,
                    po[hi:]
                ], axis=0)

        xo, po = trim_to_len_multiple_of_three(
            xo,
            po
        )

        xs.append(xo)

        ys.append(1)

        metas.append({
            "type": META_DURATION_ANOMALY,
            "abnormal_gen": "boundary_jitter",
        })

        rels.append(relk)

        phases.append(po)

        transitions.append(
            build_transition_matrix_from_phase(po)
        )

        # =====================================================
        # SHORTENED TRANSITION
        #
        # phase2 明显缩短
        # =====================================================

        xm = feat.astype(np.float32).copy()

        pm = ph_L.copy()

        missing_phase = 1

        if L >= 12:

            s1, s2 = _phase_split_bounds(
                pm,
                L
            )

            phase2_idx = np.where(pm == 1)[0]

            if len(phase2_idx) >= 6:

                keep_ratio = rng.uniform(
                    0.4,
                    0.7
                )

                keep_n = max(
                    2,
                    int(len(phase2_idx) * keep_ratio)
                )

                keep_mask = np.ones(L, dtype=bool)

                drop_idx = phase2_idx[keep_n:]

                keep_mask[drop_idx] = False

                xm = xm[keep_mask]
                pm = pm[keep_mask]

        xm, pm = trim_to_len_multiple_of_three(
            xm,
            pm
        )

        xs.append(xm)

        ys.append(1)

        metas.append({
            "type": META_MISSING,
            "abnormal_gen": "shortened_transition",
            "missing_phase": int(missing_phase),
        })

        rels.append(relk)

        phases.append(pm)

        transitions.append(
            build_transition_matrix_from_phase(pm)
        )

    return xs, ys, metas, rels, phases, transitions


# ---------------------------------------------------------------------------
# STEP 5：可视化
# ---------------------------------------------------------------------------


def visualize_motion_phase(
    out_png: str,
    feat: np.ndarray,
    motion_raw: np.ndarray,
    motion_smooth: np.ndarray,
    s1: int,
    s2: int,
    peak_pair: Tuple[int, int],
    title: str = "",
) -> None:
    """单视频调试图：motion curve + 峰 + 三 phase 底色。"""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    T = int(feat.shape[0])
    L = max(0, T - 1)
    fig, axes = plt.subplots(2, 1, figsize=(10, 5), sharex=True, gridspec_kw={"height_ratios": [2, 1]})
    ax0, ax1 = axes
    xs = np.arange(L, dtype=np.float32) if L > 0 else np.zeros(0)

    if L > 0 and motion_smooth.size == L:
        ax0.plot(xs, motion_raw, color="#9aa0a6", linewidth=1.0, label="motion (raw)")
        ax0.plot(xs, motion_smooth, color="#1a73e8", linewidth=1.5, label="motion (smooth)")
        p1, p2 = peak_pair
        ax0.axvline(p1, color="red", linestyle="--", linewidth=1.0, label="peak1")
        ax0.axvline(p2, color="darkred", linestyle="--", linewidth=1.0, label="peak2")
    ax0.set_ylabel("distance")
    ax0.legend(loc="upper right", fontsize=8)
    ax0.set_title(title or "motion curve & peaks")

    ph = build_phase_labels(T, s1, s2)
    ax1.step(np.arange(T), ph, where="mid", color="#188038")
    ax1.set_yticks([0, 1, 2])
    ax1.set_ylabel("phase")
    ax1.set_xlabel("frame index (feature timeline)")
    for x0, x1, col in ((0, s1, "#e8f0fe"), (s1, s2, "#fce8e6"), (s2, T, "#e6f4ea")):
        ax1.axvspan(x0, x1, color=col, alpha=0.35, linewidth=0)

    os.makedirs(os.path.dirname(out_png) or ".", exist_ok=True)
    fig.tight_layout()
    fig.savefig(out_png, dpi=120)
    plt.close(fig)


# ---------------------------------------------------------------------------
# 路径 / 加载（与 build_ucf101_dismantling4_style_dataset 一致）
# ---------------------------------------------------------------------------


def _path_matches_ucf_four_classes(
    npy_path: str, split_dir: str, targets: frozenset[str]
) -> bool:
    rel = os.path.relpath(npy_path, split_dir)
    parts = rel.replace("\\", "/").split("/")
    return any(p in targets for p in parts[:-1])


def load_split(
    feature_dir: str,
    split: str,
    *,
    class_filter: bool,
    target_classes: frozenset[str],
) -> Dict[str, np.ndarray]:
    split_dir = os.path.join(feature_dir, split)
    if not os.path.exists(split_dir):
        raise ValueError("{} 不存在".format(split_dir))

    videos: Dict[str, np.ndarray] = {}
    skipped_filter = 0

    for root, _, files in os.walk(split_dir):
        for f in files:
            if not f.endswith(".npy"):
                continue
            path = os.path.join(root, f)
            if class_filter and not _path_matches_ucf_four_classes(
                path, split_dir, target_classes
            ):
                skipped_filter += 1
                continue

            arr = np.load(path)
            if arr.ndim == 1:
                arr = np.tile(arr.reshape(1, -1), (10, 1))
            if arr.ndim != 2:
                continue
            videos[path] = arr.astype(np.float32)

    print("[{}] Loaded videos: {} (class_filter={})".format(split, len(videos), class_filter))
    if class_filter and skipped_filter:
        print("  skipped by class filter (paths): {}".format(skipped_filter))
    return videos


def _rel_key(path: str, split_dir: str) -> str:
    return os.path.relpath(path, split_dir).replace("\\", "/")


# fullvideo: train/Mixing/v_Mixing_g01_c01_full_dinov2_lstm.npy  → Mixing/v_Mixing_g01_c01
# 关键帧:   train/Mixing/v_Mixing_g01_c01/v_Mixing_g01_c01_lstm.npy → Mixing/v_Mixing_g01_c01
_PHASE_FN_SUFFIXES = (
    "_full_dinov2_lstm",
    "_dinov2_lstm",
    "_full_lstm",
    "_lstm",
)


def trim_to_len_multiple_of_three(
    feat: np.ndarray, pl: np.ndarray
) -> Tuple[np.ndarray, np.ndarray]:
    """
    保证长度可被 3 整除且 **至少 3 帧**（multitask 需要）。
    若截断后长度 <3（例如原长 1～2），则重复末帧 pad 到 3，避免出现空序列。
    """
    feat = np.asarray(feat, dtype=np.float32)
    pl = np.asarray(pl, dtype=np.int64).ravel()
    L = int(len(feat))
    if L == 0:
        raise ValueError("trim_to_len_multiple_of_three: 空特征序列")
    r = L % 3
    if r == 0:
        return feat.copy(), pl.copy()
    cut = L - r
    if cut >= 3:
        return feat[:cut].copy(), pl[:cut].copy()
    need = int(3 - L)
    pad_f = np.repeat(feat[-1:], need, axis=0)
    pad_p = np.full(need, int(pl[-1]), dtype=np.int64)
    return (
        np.concatenate([feat, pad_f], axis=0).astype(np.float32),
        np.concatenate([pl, pad_p], axis=0).astype(np.int64),
    )


def phase_match_key(rel: str) -> str:
    """
    将「同一 UCF 视频」在不同缓存目录下的相对路径，映射为统一键：{类名}/{视频 stem}。

    否则 fullvideo（扁平文件名）与关键帧（多一层视频子目录 + 不同 npy 后缀）无法对齐，
    会出现大量 “无对应 fullvideo phase” 的误报。
    """
    rel = rel.replace("\\", "/").strip("/")
    parts = rel.split("/")
    if len(parts) < 2:
        return rel
    cls = parts[0]
    fn = parts[-1]
    if not fn.lower().endswith(".npy"):
        return rel
    stem = fn[:-4]
    for suf in _PHASE_FN_SUFFIXES:
        if stem.endswith(suf):
            stem = stem[: -len(suf)]
            break
    return "{}/{}".format(cls, stem)


# ----- 与 build_ucf101_dismantling4_style_dataset 对齐的异常与 pad -----


def early_stop(video: np.ndarray, rng: random.Random) -> np.ndarray:
    ratio = rng.uniform(0.1, 0.5)
    n = max(1, int(len(video) * ratio))
    return video[:n]


def legacy_transition_corrupt(video: np.ndarray, rng: random.Random) -> np.ndarray:
    """窄窗内打乱帧序（无 phase 标签时的 legacy 近似 transition corruption）。"""
    x = video.copy()
    if len(x) < 8:
        return x
    w = max(2, int(len(x) * rng.uniform(0.05, 0.14)))
    w = min(w, len(x) - 1)
    start = rng.randint(0, len(x) - w)
    seg = x[start : start + w].copy()
    order = list(range(len(seg)))
    rng.shuffle(order)
    x[start : start + w] = seg[order]
    return x


def legacy_duration_repeat(video: np.ndarray, rng: random.Random) -> np.ndarray:
    """legacy：重复插入局部片段以拉长序列。"""
    x = video.copy().astype(np.float32)
    if len(x) < 6:
        return x
    w = rng.randint(2, max(3, len(x) // 5))
    if w >= len(x):
        w = max(2, len(x) // 3)
    st = rng.randint(0, max(1, len(x) - w))
    block = x[st : st + w].copy()
    rep = rng.randint(2, 4)
    ins = np.concatenate([block] * rep, axis=0)
    return np.concatenate([x[: st + w], ins, x[st + w :]], axis=0).astype(np.float32)


def missing_replace(video: np.ndarray, videos: dict, rng: random.Random) -> np.ndarray:
    x = video.copy()

    if len(x) < 6:
        return x

    ratio = rng.uniform(0.2, 0.4)
    seg_len = max(1, int(len(x) * ratio))

    start = rng.randint(0, len(x) - seg_len)

    video_list = [v for v in videos.values() if not np.array_equal(v, video)]

    if len(video_list) == 0:
        return x

    idx = rng.randint(0, len(video_list) - 1)
    other = video_list[idx]

    if len(other) >= seg_len:
        replace = other[:seg_len]
    else:
        idx_rows = rng.choices(range(len(other)), k=seg_len)
        replace = other[idx_rows]

    x[start : start + seg_len] = replace
    return x


def build_samples_once(
    videos: dict, rng: random.Random, *, split_dir_for_rel: str | None = None
):
    """
    若传入 split_dir_for_rel（train 或 test 下的 split 根，如 .../feature_dir/train），
    则额外返回与每条样本对齐的 UCF **相对路径键**（与 fullvideo manifest 一致）。
    """
    keys = list(videos.keys())
    xs, ys, metas = [], [], []
    rels: List[str] = []
    split_dir_for_rel = (
        os.path.normpath(split_dir_for_rel) if split_dir_for_rel else None
    )

    for vid in keys:
        feat = videos[vid]
        relk = _rel_key(vid, split_dir_for_rel) if split_dir_for_rel else ""

        xs.append(feat.copy())
        ys.append(0)
        metas.append({"type": META_NORMAL})
        if split_dir_for_rel:
            rels.append(relk)

        others = [k for k in keys if k != vid]
        if not others:
            continue

        xs.append(early_stop(feat, rng))
        ys.append(1)
        metas.append({"type": META_EARLY})
        if split_dir_for_rel:
            rels.append(relk)

        xs.append(legacy_transition_corrupt(feat, rng))
        ys.append(1)
        metas.append({"type": META_TRANSITION_CORRUPT})
        if split_dir_for_rel:
            rels.append(relk)

        xs.append(legacy_duration_repeat(feat, rng))
        ys.append(1)
        metas.append({"type": META_DURATION_ANOMALY})
        if split_dir_for_rel:
            rels.append(relk)

        xs.append(missing_replace(feat, videos, rng))
        ys.append(1)
        metas.append({"type": META_MISSING})
        if split_dir_for_rel:
            rels.append(relk)

    if split_dir_for_rel:
        return xs, ys, metas, rels
    return xs, ys, metas


def pad_or_truncate(x: np.ndarray, max_len: int, rng: random.Random) -> np.ndarray:
    x = np.asarray(x, dtype=np.float32)
    if len(x) > max_len:
        return x[:max_len].astype(np.float32)
    if len(x) == 0:
        raise ValueError("empty sequence")

    need = max_len - len(x)
    pad_feat = np.repeat(x[-1:], need, axis=0)
    tiny_noise = np.random.normal(
        0,
        0.001,
        size=pad_feat.shape,
    ).astype(np.float32)
    pad_feat = pad_feat + tiny_noise

    return np.concatenate([x, pad_feat], axis=0).astype(np.float32)


def print_seq_length_report(tag: str, xs: list, metas: list) -> None:
    by_type: Dict[str, List[int]] = defaultdict(list)
    for x, m in zip(xs, metas):
        t = m.get("type", "?") if isinstance(m, dict) else "?"
        by_type[str(t)].append(int(len(x)))
    print("[{}] seq len BEFORE pad (by meta['type']):".format(tag))
    order = (
        "Normal",
        "Early",
        "TransitionCorrupt",
        "DurationAnomaly",
        "Missing",
        "Shuffle",
    )
    for t in order:
        if t not in by_type:
            continue
        arr = np.asarray(by_type[t], dtype=np.float64)
        print(
            "  {:8s} n={:5d} mean={:6.2f} min={:4d} max={:4d} std={:5.2f}".format(
                t, len(arr), float(arr.mean()), int(arr.min()), int(arr.max()), float(arr.std())
            )
        )


def balance(
    xs,
    ys,
    metas,
    rels: Optional[List[str]] = None,
    phases: Optional[List[np.ndarray]] = None,
    transitions: Optional[List[np.ndarray]] = None,
):
    idx0 = [i for i, y in enumerate(ys) if y == 0]
    idx1 = [i for i, y in enumerate(ys) if y == 1]
    n = min(len(idx0), len(idx1))
    keep = idx0[:n] + idx1[:n]
    ox = [xs[i] for i in keep]
    oy = [ys[i] for i in keep]
    om = [metas[i] for i in keep]
    if rels is None and phases is None:
        return ox, oy, om
    if rels is not None and phases is None:
        or_ = [rels[i] for i in keep]
        return ox, oy, om, or_
    if rels is not None and phases is not None and transitions is None:
        or_ = [rels[i] for i in keep]
        op = [phases[i] for i in keep]
        return ox, oy, om, or_, op
    if rels is not None and phases is not None and transitions is not None:
        or_ = [rels[i] for i in keep]
        op = [phases[i] for i in keep]
        ot = [transitions[i] for i in keep]
        return ox, oy, om, or_, op, ot
    raise ValueError("balance: rels/phases/transitions 参数组合无效")


def _compute_phase_table_for_split(
    fullvideo_videos: Dict[str, np.ndarray],
    split_dir_fv: str,
    *,
    dist: str,
    smooth_window: int,
    min_phase_frac: float,
    margin_frac: float,
    min_peak_frac: float,
    visualize_dir: Optional[str],
    visualize_n: int,
    manifest_fh,
) -> Dict[str, Dict[str, Any]]:
    """返回 phase_match_key -> phase 元数据（基于 fullvideo）。"""
    out: Dict[str, Dict[str, Any]] = {}
    viz_left = int(max(0, visualize_n))
    for path, fv in fullvideo_videos.items():
        rel = _rel_key(path, split_dir_fv)
        mk = phase_match_key(rel)
        T = int(fv.shape[0])
        raw = compute_motion_curve(fv, dist=dist)  # type: ignore[arg-type]
        if raw.size == 0:
            s1, s2 = _fallback_boundaries(T, max(1, T // 8))
            ph = build_phase_labels(T, s1, s2)
            rec = {
                "rel_path": rel,
                "match_key": mk,
                "T": T,
                "s1": s1,
                "s2": s2,
                "peak_p1": max(0, s1 - 1),
                "peak_p2": max(0, s2 - 1),
                "dist": dist,
                "smooth_window": smooth_window,
                "fallback": "empty_motion",
                "phase_labels": ph,
            }
            if mk in out:
                print(
                    "[WARN] fullvideo phase match_key 重复，后者覆盖前者: {} (was {}, now {})".format(
                        mk, out[mk].get("rel_path"), rel
                    )
                )
            out[mk] = rec
            manifest_fh.write(json.dumps(rec, default=_json_default) + "\n")
            continue

        sm = smooth_curve(raw, window=smooth_window)
        min_phase_len = max(2, int(round(min_phase_frac * T)))
        margin = max(1, int(round(margin_frac * (T - 1))))
        min_peak_distance = max(1, int(round(min_peak_frac * (T - 1))))

        s1, s2, (p1, p2) = find_phase_boundaries(
            sm,
            T,
            min_phase_len=min_phase_len,
            margin=margin,
            min_peak_distance=min_peak_distance,
        )
        ph = build_phase_labels(T, s1, s2)
        rec = {
            "rel_path": rel,
            "match_key": mk,
            "T": T,
            "s1": int(s1),
            "s2": int(s2),
            "peak_p1": int(p1),
            "peak_p2": int(p2),
            "dist": dist,
            "smooth_window": int(smooth_window),
            "min_phase_len": int(min_phase_len),
            "margin_motion": int(margin),
            "min_peak_distance": int(min_peak_distance),
            "fallback": None,
            "phase_labels": ph,
        }
        if mk in out:
            print(
                "[WARN] fullvideo phase match_key 重复，后者覆盖前者: {} (was {}, now {})".format(
                    mk, out[mk].get("rel_path"), rel
                )
            )
        out[mk] = rec
        slim = {k: v for k, v in rec.items() if k not in ("motion_raw", "motion_smooth", "phase_labels")}
        slim["motion_raw_len"] = int(raw.size)
        manifest_fh.write(json.dumps(slim, default=_json_default) + "\n")

        if visualize_dir and viz_left > 0:
            png = os.path.join(visualize_dir, "{}__{}.png".format(os.path.basename(split_dir_fv), rel.replace("/", "__")))
            try:
                visualize_motion_phase(
                    png,
                    fv,
                    raw,
                    sm,
                    s1,
                    s2,
                    (p1, p2),
                    title=rel,
                )
                viz_left -= 1
            except Exception as e:
                print("[viz] skip {}: {}".format(rel, e))
    return out


def _json_default(o):
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, (np.floating, np.integer)):
        return o.item()
    raise TypeError


def _enrich_meta_and_phase_rows(
    xs: List[np.ndarray],
    metas: List[dict],
    rel_per_row: List[str],
    phase_by_rel: Dict[str, Dict[str, Any]],
    max_len: int,
) -> Tuple[List[dict], np.ndarray]:
    """为每条样本写 meta 相位字段，并构造 phase_labels (N,max_len)。"""
    new_metas: List[dict] = []
    phase_rows: List[np.ndarray] = []

    for x, m0, rel in zip(xs, metas, rel_per_row):
        m = dict(m0)
        mk = phase_match_key(rel)
        info = phase_by_rel.get(mk) or phase_by_rel.get(rel)
        if info is None:
            m["phase_source"] = "missing_lookup"
            m["phase_s1_fv"] = None
            m["phase_s2_fv"] = None
            m["phase_boundary_ratio"] = None
            pl = np.full(max_len, -1, dtype=np.int64)
        else:
            T_fv = int(info["T"])
            s1 = int(info["s1"])
            s2 = int(info["s2"])
            ph_fv = np.asarray(info["phase_labels"], dtype=np.int64)
            m["phase_source"] = "fullvideo_motion"
            m["phase_s1_fv"] = s1
            m["phase_s2_fv"] = s2
            m["phase_boundary_ratio"] = [float(s1) / max(T_fv, 1), float(s2) / max(T_fv, 1)]
            m["source_rel_path"] = rel
            m["phase_match_key"] = mk
            m["T_fullvideo"] = T_fv
            pl_raw = resample_phase_labels(ph_fv, len(x))
            pl = pad_or_truncate_phase(pl_raw, max_len)
        new_metas.append(m)
        phase_rows.append(pl)

    return new_metas, np.stack(phase_rows, axis=0)


def main():
    parser = argparse.ArgumentParser(
        description="UCF101 四类 + fullvideo motion phase + dismantling4-style 合成"
    )
    parser.add_argument(
        "--fullvideo_feature_dir",
        required=True,
        help="仅用于计算 phase 的 fullvideo 特征根目录（含 train/ test/）",
    )
    parser.add_argument(
        "--feature_dir",
        default=None,
        help="用于 X 的特征根目录；默认与 fullvideo_feature_dir 相同",
    )
    parser.add_argument("--output_dir", required=True)
    parser.add_argument("--max_len", type=int, default=30)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--no_class_filter",
        action="store_true",
        help="不按四类文件夹名过滤",
    )
    parser.add_argument(
        "--motion_dist",
        choices=("cosine", "l2"),
        default="cosine",
        help="相邻帧距离：默认 cosine（1 - cos sim）",
    )
    parser.add_argument("--smooth_window", type=int, default=5, choices=(3, 5, 7, 9))
    parser.add_argument(
        "--min_phase_frac",
        type=float,
        default=0.12,
        help="每段最少帧数 ≈ max(2, floor(frac * T))",
    )
    parser.add_argument(
        "--margin_frac",
        type=float,
        default=0.06,
        help="motion 序列两端不取峰的边界比例（相对 T-1）",
    )
    parser.add_argument(
        "--min_peak_frac",
        type=float,
        default=0.08,
        help="两峰在 motion 轴上最小索引间距 ≈ floor(frac * (T-1))",
    )
    parser.add_argument(
        "--visualize_dir",
        default=None,
        help="若指定则对若干视频导出 motion+phase 调试图（需 matplotlib）",
    )
    parser.add_argument("--visualize_n", type=int, default=0, help="每个 split 最多可视化视频数")
    parser.add_argument(
        "--legacy_local_abnormal",
        action="store_true",
        help="仍用 legacy 窄窗扰动 + 重复片段 + missing_replace；默认用 transition/duration/phase_missing（流程级）",
    )

    args = parser.parse_args()
    rng = random.Random(args.seed)
    np.random.seed(args.seed)
    use_filter = not args.no_class_filter
    feat_dir = args.feature_dir or args.fullvideo_feature_dir

    os.makedirs(args.output_dir, exist_ok=True)
    manifest_path = os.path.join(args.output_dir, "motion_phase_manifest.jsonl")

    with open(manifest_path, "w", encoding="utf-8") as mf:
        phase_train = _compute_phase_table_for_split(
            load_split(
                args.fullvideo_feature_dir,
                "train",
                class_filter=use_filter,
                target_classes=TARGET_CLASSES_UCF101,
            ),
            os.path.join(args.fullvideo_feature_dir, "train"),
            dist=args.motion_dist,
            smooth_window=args.smooth_window,
            min_phase_frac=args.min_phase_frac,
            margin_frac=args.margin_frac,
            min_peak_frac=args.min_peak_frac,
            visualize_dir=args.visualize_dir,
            visualize_n=args.visualize_n,
            manifest_fh=mf,
        )
        phase_test = _compute_phase_table_for_split(
            load_split(
                args.fullvideo_feature_dir,
                "test",
                class_filter=use_filter,
                target_classes=TARGET_CLASSES_UCF101,
            ),
            os.path.join(args.fullvideo_feature_dir, "test"),
            dist=args.motion_dist,
            smooth_window=args.smooth_window,
            min_phase_frac=args.min_phase_frac,
            margin_frac=args.margin_frac,
            min_peak_frac=args.min_peak_frac,
            visualize_dir=args.visualize_dir,
            visualize_n=args.visualize_n,
            manifest_fh=mf,
        )

    train_videos = load_split(
        feat_dir,
        "train",
        class_filter=use_filter,
        target_classes=TARGET_CLASSES_UCF101,
    )
    test_videos = load_split(
        feat_dir,
        "test",
        class_filter=use_filter,
        target_classes=TARGET_CLASSES_UCF101,
    )

    split_train_feat = os.path.join(feat_dir, "train")
    split_test_feat = os.path.join(feat_dir, "test")
    for k in train_videos.keys():
        rk = _rel_key(k, split_train_feat)
        if phase_match_key(rk) not in phase_train:
            print(
                "[WARN] train 特征无对应 fullvideo phase（按 match_key）: {}  key={}".format(
                    rk, phase_match_key(rk)
                )
            )
    for k in test_videos.keys():
        rk = _rel_key(k, split_test_feat)
        if phase_match_key(rk) not in phase_test:
            print(
                "[WARN] test 特征无对应 fullvideo phase（按 match_key）: {}  key={}".format(
                    rk, phase_match_key(rk)
                )
            )

    if args.legacy_local_abnormal:
        X_train, y_train, meta_train, rel_train = build_samples_once(
            train_videos, rng, split_dir_for_rel=split_train_feat
        )
        X_test, y_test, meta_test, rel_test = build_samples_once(
            test_videos, rng, split_dir_for_rel=split_test_feat
        )
        X_train, y_train, meta_train, rel_train = balance(
            X_train, y_train, meta_train, rel_train
        )
        X_test, y_test, meta_test, rel_test = balance(X_test, y_test, meta_test, rel_test)
        meta_train2, phase_train_arr = _enrich_meta_and_phase_rows(
            X_train, meta_train, rel_train, phase_train, args.max_len
        )
        meta_test2, phase_test_arr = _enrich_meta_and_phase_rows(
            X_test, meta_test, rel_test, phase_test, args.max_len
        )
    else:
        (
            X_train,
            y_train,
            meta_train,
            rel_train,
            ph_tr,
            trans_tr,
        ) = build_samples_phase_abnormal(
            train_videos, phase_train, rng, split_train_feat
        )
        (
            X_test,
            y_test,
            meta_test,
            rel_te,
            ph_te,
            trans_te,
        ) = build_samples_phase_abnormal(
            test_videos, phase_test, rng, split_test_feat
        )
        (
            X_train,
            y_train,
            meta_train,
            rel_train,
            ph_tr,
            trans_tr,
        ) = balance(
            X_train,
            y_train,
            meta_train,
            rel_train,
            ph_tr,
            trans_tr,
        )
        (
            X_test,
            y_test,
            meta_test,
            rel_te,
            ph_te,
            trans_te,
        ) = balance(
            X_test,
            y_test,
            meta_test,
            rel_te,
            ph_te,
            trans_te,
        )
        meta_train2 = merge_meta_with_fv_fields(meta_train, rel_train, phase_train)
        meta_test2 = merge_meta_with_fv_fields(meta_test, rel_te, phase_test)
        phase_train_arr = np.stack([pad_or_truncate_phase(p, args.max_len) for p in ph_tr])
        phase_test_arr = np.stack([pad_or_truncate_phase(p, args.max_len) for p in ph_te])
        transition_train_arr = np.stack(trans_tr).astype(np.float32)
        transition_test_arr = np.stack(trans_te).astype(np.float32)

    print("\nSplit policy: train/test 仅来自 train/ 与 test/；phase 仅来自 fullvideo 特征。")
    if args.legacy_local_abnormal:
        print("Abnormal: **legacy** 窄窗 transition + duration 重复 + missing_replace")
    else:
        print("Abnormal: transition_corrupt + duration_anomaly + phase_missing + early（无整段 shuffle）")
    print_seq_length_report("train", X_train, meta_train)
    print_seq_length_report("test ", X_test, meta_test)

    X_train = np.stack([pad_or_truncate(x, args.max_len, rng) for x in X_train])
    X_test = np.stack([pad_or_truncate(x, args.max_len, rng) for x in X_test])
    y_train = np.asarray(y_train)
    y_test = np.asarray(y_test)

    np.save(os.path.join(args.output_dir, "X_train.npy"), X_train)
    np.save(os.path.join(args.output_dir, "y_train.npy"), y_train)
    np.save(os.path.join(args.output_dir, "X_test.npy"), X_test)
    np.save(os.path.join(args.output_dir, "y_test.npy"), y_test)
    np.save(os.path.join(args.output_dir, "meta_train.npy"), np.array(meta_train2, dtype=object))
    np.save(os.path.join(args.output_dir, "meta_test.npy"), np.array(meta_test2, dtype=object))
    np.save(os.path.join(args.output_dir, "phase_labels_train.npy"), phase_train_arr)
    np.save(os.path.join(args.output_dir, "phase_labels_test.npy"), phase_test_arr)

    if not args.legacy_local_abnormal:
        np.save(
            os.path.join(args.output_dir, "transition_labels_train.npy"),
            transition_train_arr,
        )
        np.save(
            os.path.join(args.output_dir, "transition_labels_test.npy"),
            transition_test_arr,
        )

    print("\n=== DONE (UCF101 + fullvideo motion phase) ===")
    print("Train:", len(X_train), "| Test:", len(X_test))
    print("Wrote manifest:", manifest_path)
    print("Phase labels:", phase_train_arr.shape, phase_test_arr.shape)
    if not args.legacy_local_abnormal:
        print(
            "Transition labels (3×3):",
            transition_train_arr.shape,
            transition_test_arr.shape,
        )


if __name__ == "__main__":
    main()
