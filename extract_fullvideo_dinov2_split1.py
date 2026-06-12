# -*- coding: utf-8 -*-
r"""
UCF101 split1：全视频 DINOv2 视频级特征（帧特征时间维 mean-pool），与 VGG+LSTM 全视频基线对齐为每视频一向量。

- 4 类（与 anomaly 数据集一致）：Hammering, CuttingInKitchen, Mixing, MoppingFloor
- 逐帧 resize 到 (240, 360) BGR，按批送入 DINOv2，得到 (T, D)，再对时间维 mean → (D,)
- 保存为 **v_xxx_full_dinov2_lstm.npy**（必须以 `_lstm.npy` 结尾，供 build_ucf101_anomaly_dataset_fullvideo 扫描）

依赖：torch, opencv-python, PyYAML；与关键帧管线共用 config/dinov2_feature_extract.py。
"""

from __future__ import absolute_import, division, print_function

import argparse
import json
import os
import sys
import time
from collections import OrderedDict

import cv2
import numpy as np

_ROOT = os.path.dirname(os.path.abspath(__file__))
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

from config.load_config import load_ucf101_keyframe_config  # noqa: E402
from dinov2_feature_extract import build_dinov2_feature_extractor  # noqa: E402

# 与 build_ucf101_anomaly_dataset_fullvideo / 关键帧 4 类实验一致
TARGET_CLASSES = {
    "Hammering",
    "CuttingInKitchen",
    "Mixing",
    "MoppingFloor",
}

RESIZE_H, RESIZE_W = 240, 360
DEFAULT_OUTPUT_ROOT = os.path.join(
    _ROOT, "feature_cache_ucf101_4cls_split1_fullvideo_dinov2"
)
DEFAULT_CHECKPOINT_NAME = "fullvideo_dinov2_checkpoint_split1.json"


def _resolve_loaded_config_path(explicit_arg):
    """
    与 load_ucf101_keyframe_config 实际选中的文件一致，用于解析 dinov2_local_weights 相对路径。
    """
    if explicit_arg:
        p = os.path.normpath(os.path.abspath(explicit_arg))
        if os.path.isfile(p):
            return p
    for candidate in (
        os.path.join(_ROOT, "config", "ucf101_keyframe_config.yaml"),
        os.path.join(_ROOT, "ucf101_keyframe_config.yaml"),
    ):
        if os.path.isfile(candidate):
            return os.path.abspath(candidate)
    return os.path.abspath(os.path.join(_ROOT, "config", "ucf101_keyframe_config.yaml"))


def resolve_local_weights_path(weight_ref, config_dir):
    """
    与 prepare_feature_cache / 关键帧管线一致：支持绝对路径，或相对工程根、相对 config 目录。
    """
    if weight_ref is None:
        return None
    w = str(weight_ref).strip()
    if not w or w.lower() in ("null", "none", "~", ""):
        return None
    w = os.path.normpath(os.path.expanduser(w))
    # 已是绝对路径则直接返回（由调用方检查是否存在），避免误拼到相对搜索路径上
    if os.path.isabs(w):
        return w
    candidates = [
        os.path.join(_ROOT, w),
        os.path.join(config_dir, w),
        os.path.normpath(os.path.join(config_dir, "..", w)),
    ]
    for c in candidates:
        c = os.path.normpath(c)
        if os.path.isfile(c):
            return c
    # 返回最可能的路径便于报错提示
    return os.path.normpath(os.path.join(_ROOT, w))


def load_split_list(split_root, which):
    if which == "train":
        fn = os.path.join(split_root, "trainlist01.txt")
    elif which == "test":
        fn = os.path.join(split_root, "testlist01.txt")
    else:
        raise ValueError("which 必须是 'train' 或 'test'")

    if not os.path.isfile(fn):
        raise FileNotFoundError("split 文件不存在: {}".format(fn))

    items = []
    with open(fn, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            parts = line.split()
            rel_path = parts[0].replace("\\", "/")
            cls = rel_path.split("/")[0]
            if cls not in TARGET_CLASSES:
                continue
            items.append(
                {
                    "subset": which,
                    "class_name": cls,
                    "rel_path": rel_path,
                }
            )
    return items


def load_checkpoint(path):
    if not os.path.isfile(path):
        return {}
    try:
        with open(path, "r", encoding="utf-8") as f:
            return json.load(f)
    except Exception:
        return {}


def save_checkpoint(path, state):
    d = os.path.dirname(path)
    if d:
        os.makedirs(d, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(state, f, ensure_ascii=False, indent=2)


def extract_video_feature_dinov2_mean(
    video_path,
    extractor,
    read_batch_frames=16,
    max_frames=0,
    frame_stride=1,
):
    """
    全视频帧 → DINOv2 (T, D) → mean → (D,) float32
    max_frames>0 时在均匀采样至多 max_frames 帧上提特征（加速长视频）。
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


def parse_args():
    p = argparse.ArgumentParser(description="UCF101 全视频 DINOv2 特征（split1, 4 类）")
    p.add_argument(
        "--config",
        type=str,
        default=None,
        help="YAML 配置（默认 config/ucf101_keyframe_config.yaml），用于 feature.dinov2_*",
    )
    p.add_argument(
        "--video_root",
        type=str,
        default=None,
        help="UCF101 视频根（含类别子目录），默认从 config dataset.root",
    )
    p.add_argument(
        "--split_root",
        type=str,
        default=None,
        help="含 trainlist01.txt / testlist01.txt 的目录，默认 <video_root 上级目录>/split1",
    )
    p.add_argument(
        "--output_root",
        type=str,
        default=DEFAULT_OUTPUT_ROOT,
        help="特征输出根目录",
    )
    p.add_argument(
        "--dinov2_local_weights",
        type=str,
        default=None,
        help="覆盖 YAML 中 feature.dinov2_local_weights（与 prepare_feature_cache 相同）",
    )
    p.add_argument(
        "--allow_hf_download",
        action="store_true",
        help="允许从 HuggingFace 等在线拉取权重（默认关闭，仅使用 YAML/CLI 指定的本地文件）",
    )
    p.add_argument(
        "--read_batch_frames",
        type=int,
        default=16,
        help="OpenCV 读入多少帧再送一批给 DINOv2（省显存）",
    )
    p.add_argument(
        "--max_frames",
        type=int,
        default=0,
        help="每视频最多用于池化的帧数，0=不限制（长视频可设 300~512 加速）",
    )
    p.add_argument(
        "--frame_stride",
        type=int,
        default=1,
        help="抽帧步长，2 表示每隔一帧取一帧",
    )
    return p.parse_args()


def main():
    args = parse_args()
    yaml_cfg = load_ucf101_keyframe_config(args.config) if args.config else load_ucf101_keyframe_config()
    config_path = _resolve_loaded_config_path(args.config)
    config_dir = os.path.dirname(config_path)

    ds = yaml_cfg.get("dataset") or {}
    video_root = args.video_root or ds.get("root")
    if not video_root:
        raise ValueError("请指定 --video_root 或在 YAML 中设置 dataset.root")
    video_root = os.path.normpath(str(video_root))

    split_root = args.split_root or os.path.join(
        os.path.dirname(video_root), "split1"
    )
    split_root = os.path.normpath(str(split_root))

    output_root = os.path.normpath(args.output_root)
    checkpoint_path = os.path.join(output_root, DEFAULT_CHECKPOINT_NAME)

    feat_cfg = dict(yaml_cfg.get("feature") or {})
    if args.dinov2_local_weights:
        feat_cfg["dinov2_local_weights"] = args.dinov2_local_weights
    elif os.environ.get("UCF101_DINOV2_LOCAL_WEIGHTS"):
        feat_cfg["dinov2_local_weights"] = os.environ.get("UCF101_DINOV2_LOCAL_WEIGHTS")

    lw_ref = feat_cfg.get("dinov2_local_weights")
    lw_abs = resolve_local_weights_path(lw_ref, config_dir) if lw_ref else None
    if lw_abs and os.path.isfile(lw_abs):
        feat_cfg["dinov2_local_weights"] = lw_abs
    elif not args.allow_hf_download:
        raise FileNotFoundError(
            "未找到 DINOv2 本地权重文件（将不会访问 HuggingFace）。\n"
            "  配置项: feature.dinov2_local_weights（应与关键帧 prepare_feature_cache 使用相同路径）\n"
            "  当前 YAML: {}\n"
            "  解析参考路径: {!r}\n"
            "  解析结果: {!r}\n"
            "请将 .safetensors/.pth 放到上述路径之一，或修改 YAML，或传 --dinov2_local_weights；"
            "若必须在线下载可加: --allow_hf_download".format(
                config_path, lw_ref, lw_abs
            )
        )
    else:
        # 在线模式：去掉无效本地路径，避免 dinov2_feature_extract 报「文件不存在」
        feat_cfg.pop("dinov2_local_weights", None)

    cfg_for_ext = {"feature": feat_cfg}

    print("配置文件:", config_path)
    if feat_cfg.get("dinov2_local_weights"):
        print("DINOv2 本地权重:", feat_cfg["dinov2_local_weights"])
    else:
        print("DINOv2: 使用在线/预训练权重（--allow_hf_download）")

    print("视频根目录:", video_root)
    print("split 目录:", split_root)
    print("输出根目录:", output_root)
    print("checkpoint:", checkpoint_path)

    train_items = load_split_list(split_root, "train")
    test_items = load_split_list(split_root, "test")
    items = train_items + test_items

    if not items:
        print("没有匹配到目标 4 类样本，检查 split 路径与类别名。")
        return

    print(
        "总样本数(4类, split1): train={} test={} total={}".format(
            len(train_items), len(test_items), len(items)
        )
    )

    video_entries = []
    for it in items:
        subset = it["subset"]
        cls = it["class_name"]
        rel_path = it["rel_path"]
        abs_path = os.path.join(video_root, *rel_path.split("/"))
        video_name = os.path.splitext(os.path.basename(rel_path))[0]
        out_dir = os.path.join(output_root, subset, cls)
        out_path = os.path.join(out_dir, video_name + "_full_dinov2_lstm.npy")
        video_entries.append(
            OrderedDict(
                [
                    ("subset", subset),
                    ("class_name", cls),
                    ("rel_path", rel_path),
                    ("abs_path", abs_path),
                    ("out_dir", out_dir),
                    ("out_path", out_path),
                ]
            )
        )

    ckpt = load_checkpoint(checkpoint_path)
    print("构建 DINOv2 提取器...")
    extractor = build_dinov2_feature_extractor(cfg_for_ext)

    total = len(video_entries)
    success = 0
    fail = 0
    skip = 0
    t0 = time.time()
    flush_every = 20

    for idx, entry in enumerate(video_entries, start=1):
        rel_path = entry["rel_path"]
        abs_path = entry["abs_path"]
        out_path = entry["out_path"]
        subset = entry["subset"]
        cls = entry["class_name"]

        prev = ckpt.get(rel_path)
        if prev and isinstance(prev, dict) and prev.get("status") == "ok":
            skip += 1
            continue
        if os.path.isfile(out_path):
            ckpt[rel_path] = {"status": "ok", "reason": "", "subset": subset, "class": cls}
            success += 1
            continue

        if not os.path.isfile(abs_path):
            ckpt[rel_path] = {
                "status": "fail",
                "reason": "missing_video",
                "subset": subset,
                "class": cls,
            }
            fail += 1
            if idx % flush_every == 0:
                save_checkpoint(checkpoint_path, ckpt)
            continue

        try:
            os.makedirs(entry["out_dir"], exist_ok=True)
            vec, nframes = extract_video_feature_dinov2_mean(
                abs_path,
                extractor,
                read_batch_frames=max(1, args.read_batch_frames),
                max_frames=max(0, args.max_frames),
                frame_stride=max(1, args.frame_stride),
            )
            np.save(out_path, vec)
            ckpt[rel_path] = {
                "status": "ok",
                "reason": "",
                "subset": subset,
                "class": cls,
                "frames": nframes,
                "dim": int(vec.shape[0]),
            }
            success += 1
        except Exception as e:
            ckpt[rel_path] = {
                "status": "fail",
                "reason": str(e)[:500],
                "subset": subset,
                "class": cls,
            }
            fail += 1

        if idx % flush_every == 0:
            save_checkpoint(checkpoint_path, ckpt)
            dt = time.time() - t0
            print(
                "[{}/{}] ok+skip={} fail={} elapsed={:.1f}s".format(
                    idx, total, success + skip, fail, dt
                ),
                flush=True,
            )

    save_checkpoint(checkpoint_path, ckpt)
    dt = time.time() - t0
    print(
        "\n完成: total={} success={} skip={} fail={} time={:.1f}s".format(
            total, success, skip, fail, dt
        )
    )


if __name__ == "__main__":
    main()
