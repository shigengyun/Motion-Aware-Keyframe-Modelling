# -*- coding: utf-8 -*-
"""
Dismantling12: 全视频 DINOv2 特征提取（视频级 mean-pool）

输入:
- dataset_root/videos/<Class>/<Video>.mp4
- split_root/trainlist01.txt, testlist01.txt

输出:
- output_root/train/<Class>/<Video>/<Video>_full_dinov2_lstm.npy
- output_root/test/<Class>/<Video>/<Video>_full_dinov2_lstm.npy
"""

from __future__ import absolute_import, division, print_function

import argparse
import json
import os
import sys
from typing import Dict, List

import cv2
import numpy as np
import torch

_ROOT = os.path.dirname(os.path.abspath(__file__))
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

from config.load_config import load_ucf101_keyframe_config  # noqa: E402
from dinov2_feature_extract import build_dinov2_feature_extractor  # noqa: E402

# 与 extract_fullvideo_dinov2_split1 完全一致（UCF101 全视频 DINOv2）
RESIZE_H, RESIZE_W = 240, 360


def _load_split_list(split_file: str, split_name: str) -> List[Dict]:
    out = []
    with open(split_file, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            rel = line.split()[0].replace("\\", "/")
            if "/" in rel:
                cls, fn = rel.split("/", 1)
            else:
                cls, fn = "", rel
            vid = os.path.splitext(os.path.basename(fn))[0]
            out.append({"subset": split_name, "class_name": cls, "rel_path": rel, "video_id": vid})
    return out


def _extract_video_mean_feature(video_path: str, extractor, read_batch_frames: int, frame_stride: int, max_frames: int):
    """
    与 extract_fullvideo_dinov2_split1.extract_video_feature_dinov2_mean 逐行对齐：
    抽帧 → resize(360,240) → 批送 DINOv2 → vstack →（可选均匀下采样）→ mean。
    """
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise RuntimeError("无法打开视频: {}".format(video_path))
    frames = []
    chunks = []
    frame_idx = 0
    try:
        while True:
            ret, frame = cap.read()
            if not ret:
                break
            if frame_stride > 1 and (frame_idx % frame_stride) != 0:
                frame_idx += 1
                continue
            frame_idx += 1
            frame_resized = cv2.resize(
                frame, (RESIZE_W, RESIZE_H), interpolation=cv2.INTER_LINEAR
            )
            frames.append(frame_resized.astype(np.uint8))
            if len(frames) >= read_batch_frames:
                batch = np.stack(frames, axis=0)
                frames = []
                _, feat_lstm = extractor(batch, config=None)
                if feat_lstm is None or feat_lstm.size == 0:
                    raise RuntimeError("DINOv2 返回空特征: {}".format(video_path))
                chunks.append(feat_lstm)
        if frames:
            batch = np.stack(frames, axis=0)
            _, feat_lstm = extractor(batch, config=None)
            if feat_lstm is None or feat_lstm.size == 0:
                raise RuntimeError("DINOv2 返回空特征(尾批): {}".format(video_path))
            chunks.append(feat_lstm)
    finally:
        cap.release()
    if not chunks:
        raise RuntimeError("视频无有效帧: {}".format(video_path))
    feat_stack = np.vstack(chunks).astype(np.float32)  # (T, D)
    if max_frames > 0 and feat_stack.shape[0] > max_frames:
        idx = np.linspace(0, feat_stack.shape[0] - 1, max_frames).astype(np.int64)
        feat_stack = feat_stack[idx]
    n_feat_frames = int(feat_stack.shape[0])
    out = feat_stack.mean(axis=0).astype(np.float32)
    if out.ndim != 1:
        raise ValueError("mean 后特征维度异常: {}".format(out.shape))
    return out, n_feat_frames


def main():
    p = argparse.ArgumentParser(description="Dismantling12 全视频 DINOv2 特征提取")
    p.add_argument("--dataset_root", type=str, required=True, help="Dismantling12 根目录")
    p.add_argument("--split_root", type=str, default=None, help="splits 目录，默认 <dataset_root>/splits")
    p.add_argument("--output_root", type=str, required=True, help="输出特征根目录")
    p.add_argument("--config", type=str, default=None, help="配置文件路径（读取 dinov2 相关配置）")
    p.add_argument("--dinov2_local_weights", type=str, default=None, help="本地 DINOv2 权重")
    p.add_argument(
        "--read_batch_frames",
        type=int,
        default=16,
        help="每批送入 DINOv2 的帧数（与 UCF101 extract_fullvideo_dinov2_split1 默认一致）",
    )
    p.add_argument(
        "--frame_stride",
        type=int,
        default=1,
        help="抽帧步长（与 UCF 默认 1 一致；>1 时与 UCF 同参可写进论文作统一子采样）",
    )
    p.add_argument(
        "--max_frames",
        type=int,
        default=0,
        help="0=不限制；>0 时在已提特征的时间维均匀取至多该帧数再 mean（与 UCF 脚本语义一致）",
    )
    p.add_argument(
        "--device",
        type=str,
        default=None,
        help="覆盖 YAML 的 feature.dinov2_device：cuda / cuda:0 / cpu / auto（默认读配置，一般为 auto=有 GPU 则 CUDA）",
    )
    p.add_argument(
        "--dinov2_batch_size",
        type=int,
        default=None,
        help="覆盖 feature.dinov2_batch_size；GPU 显存够时可加大（如 64、128）减少小批次循环开销",
    )
    p.add_argument("--checkpoint_name", type=str, default="fullvideo_dinov2_checkpoint_split1.json")
    args = p.parse_args()

    cfg = load_ucf101_keyframe_config(args.config) if args.config else load_ucf101_keyframe_config()
    cfg = dict(cfg)
    fcfg = dict(cfg.get("feature") or {})
    if args.dinov2_local_weights:
        fcfg["dinov2_local_weights"] = args.dinov2_local_weights
    if args.device is not None and str(args.device).strip():
        fcfg["dinov2_device"] = str(args.device).strip()
    if args.dinov2_batch_size is not None:
        fcfg["dinov2_batch_size"] = int(args.dinov2_batch_size)
    cfg["feature"] = fcfg

    dataset_root = os.path.normpath(args.dataset_root)
    split_root = os.path.normpath(args.split_root or os.path.join(dataset_root, "splits"))
    output_root = os.path.normpath(args.output_root)
    os.makedirs(output_root, exist_ok=True)

    train_list = os.path.join(split_root, "trainlist01.txt")
    test_list = os.path.join(split_root, "testlist01.txt")
    if not os.path.isfile(train_list) or not os.path.isfile(test_list):
        raise FileNotFoundError("split 文件不存在: {} / {}".format(train_list, test_list))

    items = _load_split_list(train_list, "train") + _load_split_list(test_list, "test")
    if not items:
        raise RuntimeError("未从 split 文件加载到样本")

    ckpt_path = os.path.join(output_root, args.checkpoint_name)
    if os.path.isfile(ckpt_path):
        with open(ckpt_path, "r", encoding="utf-8") as f:
            ckpt = json.load(f)
    else:
        ckpt = {}

    dev_disp = str(fcfg.get("dinov2_device", "auto"))
    print(
        "[DINOv2] feature.dinov2_device={} | torch.cuda.is_available={}".format(
            dev_disp, torch.cuda.is_available()
        ),
        flush=True,
    )
    if torch.cuda.is_available():
        try:
            print("[DINOv2] GPU: {}".format(torch.cuda.get_device_name(0)), flush=True)
        except Exception:
            pass
    elif str(dev_disp).lower() not in ("auto", "cpu") and "cuda" in str(dev_disp).lower():
        print(
            "[DINOv2] 警告: 配置为 CUDA 但当前 PyTorch 检测不到 GPU，将仍按配置建 device，可能报错或极慢。",
            flush=True,
        )
    print("构建 DINOv2 提取器...")
    extractor = build_dinov2_feature_extractor(cfg)
    ok, fail, skip = 0, 0, 0

    for i, it in enumerate(items, start=1):
        rel = it["rel_path"]
        if ckpt.get(rel, {}).get("status") == "ok":
            skip += 1
            continue
        subset = it["subset"]
        cls = it["class_name"]
        vid = it["video_id"]
        video_path = os.path.normpath(os.path.join(dataset_root, "videos", *rel.split("/")))
        out_dir = os.path.join(output_root, subset, cls, vid)
        out_path = os.path.join(out_dir, "{}_full_dinov2_lstm.npy".format(vid))
        if os.path.isfile(out_path):
            ckpt[rel] = {"status": "ok", "frames": None}
            ok += 1
            continue
        try:
            os.makedirs(out_dir, exist_ok=True)
            print("[{}/{}] 提取 {} ...".format(i, len(items), rel), flush=True)
            vec, nframes = _extract_video_mean_feature(
                video_path=video_path,
                extractor=extractor,
                read_batch_frames=max(1, int(args.read_batch_frames)),
                frame_stride=max(1, int(args.frame_stride)),
                max_frames=max(0, int(args.max_frames)),
            )
            np.save(out_path, vec)
            ckpt[rel] = {"status": "ok", "frames": nframes, "dim": int(vec.shape[0])}
            ok += 1
        except Exception as e:
            ckpt[rel] = {"status": "fail", "reason": str(e)[:500]}
            fail += 1
        with open(ckpt_path, "w", encoding="utf-8") as f:
            json.dump(ckpt, f, ensure_ascii=False, indent=2)
        print("[{}/{}] ok={} skip={} fail={}".format(i, len(items), ok, skip, fail), flush=True)

    with open(ckpt_path, "w", encoding="utf-8") as f:
        json.dump(ckpt, f, ensure_ascii=False, indent=2)
    print("完成: ok={} skip={} fail={}".format(ok, skip, fail))
    print("输出目录:", output_root)


if __name__ == "__main__":
    main()

