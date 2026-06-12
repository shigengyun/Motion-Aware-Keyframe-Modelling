# -*- coding: utf-8 -*-
"""
一次性离线生成 UCF-101(101类) 的特征缓存（仅做一次，后续 Split1/2/3 复用，速度最快）

目标：
- 对每个视频生成 VGG16 卷积特征：
    ConvLSTM 输入: (N_kf, 7, 9, 512)
    LSTM   输入: (N_kf, 32256)
- 特征保存到统一缓存目录，不随 split 变化：
    {cache_root}/{class_name}/{video_id}/{video_id}_convlstm.npy
    {cache_root}/{class_name}/{video_id}/{video_id}_lstm.npy

读取来源（推荐）：
- 复用你已经跑出来的关键帧图片目录（例如 split1 下的输出），避免再次做最慢的模板匹配抽帧。
- 关键帧图片命名：keyframe_000_orig_XXXXX.jpg（由 extract_keyframes_ucf101 生成）

用法示例：
  python prepare_feature_cache.py --split 1 --workers 1

说明：
- 多进程提特征会成倍增加显存/内存占用；这里默认 workers=1（最稳）。
"""

from __future__ import absolute_import, division, print_function

import argparse
import json
import os
import sys
from typing import Any, Dict, List, Tuple

import numpy as np
import cv2
import multiprocessing as mp

_ROOT = os.path.dirname(os.path.abspath(__file__))
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

from config.load_config import load_ucf101_keyframe_config
from ucf101_splits import load_ucf101_splits_from_config
from vgg_feature_extract import build_vgg_feature_extractor


def _load_items_from_explicit_splits(dataset_root: str, train_list: str, test_list: str):
    """
    从显式 split 文件加载 (abs_path -> (cls, vid, split_type))
    列表格式: ClassName/video.mp4（可带末尾标签数字）。
    """
    root = os.path.normpath(os.path.expanduser(dataset_root))

    def _parse_one(path: str, split_type: str):
        out = {}
        if not os.path.isfile(path):
            return out
        with open(path, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                rel = line.split()[0]
                if "/" in rel:
                    cls, filename = rel.split("/", 1)
                else:
                    cls, filename = "", rel
                vid = os.path.splitext(filename)[0]
                abs_path = os.path.normpath(os.path.join(root, "videos", rel))
                out[abs_path] = (cls, vid, split_type)
        return out

    items = {}
    items.update(_parse_one(train_list, "train"))
    items.update(_parse_one(test_list, "test"))
    return items


def _list_keyframe_paths(keyframe_dir: str) -> List[str]:
    if not os.path.isdir(keyframe_dir):
        return []
    files = [f for f in os.listdir(keyframe_dir) if f.lower().endswith(".jpg") and f.startswith("keyframe_")]
    files.sort()
    return [os.path.join(keyframe_dir, f) for f in files]


def _load_keyframes_bgr(paths: List[str], target_n: int, target_hw: Tuple[int, int] = (240, 360)) -> np.ndarray:
    """
    从关键帧图片路径加载 BGR uint8。
    若数量不足 target_n，重复最后一帧补齐（保证固定 N_kf）。
    """
    if not paths:
        return np.empty((0, target_hw[0], target_hw[1], 3), dtype=np.uint8)
    imgs = []
    for p in paths[:target_n]:
        img = cv2.imread(p)
        if img is None:
            continue
        if img.shape[0] != target_hw[0] or img.shape[1] != target_hw[1]:
            img = cv2.resize(img, (target_hw[1], target_hw[0]), interpolation=cv2.INTER_LINEAR)
        imgs.append(img)
    if not imgs:
        return np.empty((0, target_hw[0], target_hw[1], 3), dtype=np.uint8)
    while len(imgs) < target_n:
        imgs.append(imgs[-1].copy())
    return np.stack(imgs, axis=0).astype(np.uint8)


# -------- 多进程 worker（CPU 环境可用） --------
_WORKER_EXTRACTOR = None
_WORKER_CFG = None


def _worker_init(cfg: Dict[str, Any]):
    """在子进程内初始化 VGG 提取器（避免每个任务重复加载权重）。"""
    global _WORKER_EXTRACTOR, _WORKER_CFG
    _WORKER_CFG = cfg
    feature_backbone = str((cfg.get("feature") or {}).get("backbone", "vgg")).lower()
    if feature_backbone == "dinov2":
        from dinov2_feature_extract import build_dinov2_feature_extractor

        _WORKER_EXTRACTOR = build_dinov2_feature_extractor(config=cfg)
    else:
        _WORKER_EXTRACTOR = build_vgg_feature_extractor(config=cfg)


def _worker_process_one(args):
    """
    处理一个视频：读取关键帧 → 提 VGG → 保存 npy。
    返回 (abs_path, status, message)
    status: "ok" | "fail"
    """
    global _WORKER_EXTRACTOR, _WORKER_CFG
    (abs_path, cls, vid, out_root, cache_root, use_all_mode, split_tag, N_kf, split_type) = args
    try:
        if use_all_mode:
            kf_dir = os.path.join(out_root, "all", cls, vid)
            kf_paths = _list_keyframe_paths(kf_dir)
        else:
            kf_dir_train = os.path.join(out_root, "split{}_{}".format(split_tag, N_kf), "train", cls, vid)
            kf_dir_test = os.path.join(out_root, "split{}_{}".format(split_tag, N_kf), "test", cls, vid)
            kf_paths = _list_keyframe_paths(kf_dir_train)
            if not kf_paths:
                kf_paths = _list_keyframe_paths(kf_dir_test)

        if not kf_paths:
            return abs_path, "fail", "no_keyframes"

        keyframes_bgr = _load_keyframes_bgr(kf_paths, target_n=N_kf, target_hw=(240, 360))
        if keyframes_bgr.size == 0:
            return abs_path, "fail", "load_keyframes"

        feat_conv, feat_lstm = _WORKER_EXTRACTOR(keyframes_bgr, config=_WORKER_CFG)
        if feat_lstm is None:
            return abs_path, "fail", "extractor"

        # 按 train/test 分子目录，供 build_ucf101_anomaly_dataset 使用
        if use_all_mode:
            dst_dir = os.path.join(cache_root, cls, vid)
        else:
            dst_dir = os.path.join(cache_root, split_type, cls, vid)
        os.makedirs(dst_dir, exist_ok=True)
        conv_path = os.path.join(dst_dir, "{}_convlstm.npy".format(vid))
        lstm_path = os.path.join(dst_dir, "{}_lstm.npy".format(vid))
        if feat_conv is not None:
            np.save(conv_path, feat_conv.astype(np.float32), allow_pickle=False)
        np.save(lstm_path, feat_lstm.astype(np.float32), allow_pickle=False)
        return abs_path, "ok", ""
    except Exception as e:
        return abs_path, "fail", str(e)


def main():
    parser = argparse.ArgumentParser(description="一次性离线生成 UCF-101 VGG16 特征缓存（复用已有关键帧图片）")
    parser.add_argument("--config", type=str, default=None, help="配置文件路径")
    parser.add_argument("--split", type=str, default="all", help="用哪个 split 的关键帧目录作为输入：'all'（从 all/ 读取）或 1/2/3（从 splitX/ 读取）")
    parser.add_argument("--workers", type=int, default=1, help="并行数（CPU 可用；会显著增加内存占用，建议 2~8）")
    parser.add_argument("--output_root", type=str, default=None, help="关键帧输出根目录（默认读 config.batch.output_root）")
    parser.add_argument("--n_kf", type=int, default=None, help="每段视频使用的关键帧数（覆盖配置中的 default_N_kf，用于 5/10/20 帧实验）")
    parser.add_argument("--cache_root", type=str, default=None, help="特征缓存根目录（默认 output_root 下的 feature_cache_ucf101_4cls_split1 或 _kf5/_kf10）")
    parser.add_argument("--classes", type=str, default=None, help="仅处理指定类别，逗号分隔，如 Hammering,CuttingInKitchen,Mixing,MoppingFloor；不传则用 config.dataset.classes 或全部")
    parser.add_argument(
        "--feature_backbone",
        type=str,
        default="vgg",
        choices=["vgg", "dinov2"],
        help="特征提取骨干网络：vgg(默认) 或 dinov2",
    )
    parser.add_argument(
        "--dinov2_local_weights",
        type=str,
        default=None,
        help="DINOv2 本地权重文件路径(.pth/.safetensors)，设置后将优先离线加载，不访问网络",
    )
    parser.add_argument(
        "--dinov2_device",
        type=str,
        default=None,
        help="覆盖 YAML 的 feature.dinov2_device（如 cuda / cuda:0 / cpu / auto），GPU 提特征时建议 cuda",
    )
    parser.add_argument("--dataset_root", type=str, default=None, help="显式数据集根目录（用于非 UCF 入口，如 Dismantling12）")
    parser.add_argument("--train_list", type=str, default=None, help="显式 train 列表文件路径（与 --dataset_root 配合）")
    parser.add_argument("--test_list", type=str, default=None, help="显式 test 列表文件路径（与 --dataset_root 配合）")
    parser.add_argument("--dataset_tag", type=str, default="ucf101", help="数据集标签，用于默认 cache 目录命名，如 ucf101/dismantling12")
    args = parser.parse_args()

    cfg = load_ucf101_keyframe_config(args.config) if args.config else load_ucf101_keyframe_config()
    cfg = dict(cfg)
    feature_cfg = dict(cfg.get("feature") or {})
    feature_cfg["backbone"] = args.feature_backbone
    if args.dinov2_local_weights:
        feature_cfg["dinov2_local_weights"] = args.dinov2_local_weights
    if args.dinov2_device is not None and str(args.dinov2_device).strip():
        feature_cfg["dinov2_device"] = str(args.dinov2_device).strip()
    cfg["feature"] = feature_cfg
    base_root = args.output_root or (cfg.get("batch") or {}).get("output_root", "output/ucf101_keyframes")
    out_root = os.path.normpath(os.path.expanduser(base_root))

    use_explicit_splits = bool(args.dataset_root and args.train_list and args.test_list)

    classes_filter = None
    if args.classes:
        classes_filter = set(c.strip() for c in args.classes.split(",") if c.strip())
    elif (not use_explicit_splits) and (cfg.get("dataset") or {}).get("classes"):
        classes_filter = set((cfg.get("dataset") or {}).get("classes", []))

    kcfg = cfg.get("keyframe_selection") or {}
    # 允许通过 --n_kf 显式指定 5/10/20 帧，便于与 split1_5/10/20 对齐
    N_kf = int(args.n_kf) if args.n_kf is not None else int(kcfg.get("default_N_kf", 20))

    if args.cache_root:
        cache_root = os.path.normpath(os.path.expanduser(args.cache_root))
    else:
        tag = (args.dataset_tag or "ucf101").lower()
        if use_explicit_splits:
            base_cache = "feature_cache_{}_split1".format(tag)
        else:
            base_cache = "feature_cache_{}_4cls_split1".format(tag) if (classes_filter and len(classes_filter) <= 10) else "feature_cache_{}_101cls".format(tag)
        cache_root = os.path.join(out_root, base_cache)
        if N_kf != 20:
            cache_root = "{}_{}".format(cache_root, N_kf)
    os.makedirs(cache_root, exist_ok=True)

    # 判断输入模式：all 或 splitX
    use_all_mode = (args.split.lower() == "all")
    
    if use_explicit_splits:
        all_items = _load_items_from_explicit_splits(
            dataset_root=args.dataset_root,
            train_list=args.train_list,
            test_list=args.test_list,
        )
        use_all_mode = False
    elif use_all_mode:
        # 全量模式：从 all/ 读取，获取所有唯一视频
        from ucf101_splits import get_all_unique_videos
        unique_videos = get_all_unique_videos(config=cfg)
        all_items = {}
        for abs_path, cls, vid in unique_videos:
            if classes_filter and cls not in classes_filter:
                continue
            all_items[abs_path] = (cls, vid, None)
    else:
        # Split 模式：从 splitX/ 读取，并记录 train/test 归属（供按 train/test 输出特征）
        try:
            split_id = int(args.split)
        except ValueError:
            raise ValueError("--split 必须是 'all' 或 1/2/3")
        splits = load_ucf101_splits_from_config(cfg)
        if split_id not in splits:
            raise ValueError("split {} 未找到".format(split_id))
        train_list, test_list = splits[split_id]
        all_items = {}  # abs_path -> (cls, vid, split_type)
        for abs_path, cls, vid in train_list:
            if classes_filter and cls not in classes_filter:
                continue
            all_items[abs_path] = (cls, vid, "train")
        for abs_path, cls, vid in test_list:
            if classes_filter and cls not in classes_filter:
                continue
            all_items[abs_path] = (cls, vid, "test")

    # checkpoint：避免重复提取
    ckpt_name = "feature_cache_checkpoint_all.json" if use_all_mode else "feature_cache_checkpoint_split{}_{}.json".format(args.split, N_kf)
    ckpt_path = os.path.join(cache_root, ckpt_name)
    if os.path.isfile(ckpt_path):
        with open(ckpt_path, "r", encoding="utf-8") as f:
            ckpt = json.load(f)
    else:
        ckpt = {}

    total = len(all_items)
    done = 0
    fail = 0

    print("特征缓存输出:", cache_root)
    print("视频总数:", total, "N_kf=", N_kf)
    print("workers:", int(args.workers))

    # 只对未完成的项目建任务列表（避免重复计算）
    tasks = []
    for abs_path, item in all_items.items():
        if ckpt.get(abs_path) == "ok":
            continue
        cls, vid = item[0], item[1]
        split_type = item[2] if len(item) > 2 else None  # all 模式无 split_type
        tasks.append((abs_path, cls, vid, out_root, cache_root, use_all_mode, args.split, N_kf, split_type or "train"))

    if not tasks:
        print("checkpoint 显示已全部完成，无需重复提取。", flush=True)
        return

    # 单进程（最稳）
    if int(args.workers) <= 1:
        if args.feature_backbone == "dinov2":
            from dinov2_feature_extract import build_dinov2_feature_extractor

            extractor = build_dinov2_feature_extractor(config=cfg)
        else:
            extractor = build_vgg_feature_extractor(config=cfg)
        for i, (abs_path, cls, vid, out_root2, cache_root2, use_all2, split_tag2, N_kf2, split_type2) in enumerate(tasks, start=1):
            try:
                if use_all2:
                    kf_dir = os.path.join(out_root2, "all", cls, vid)
                    kf_paths = _list_keyframe_paths(kf_dir)
                else:
                    # 支持 split1_5 / split1_10 / split1_20 这样的目录名
                    split_dir = "split{}".format(split_tag2)
                    if N_kf2 is not None:
                        split_dir = "{}_{}".format(split_dir, N_kf2)
                    kf_dir_train = os.path.join(out_root2, split_dir, "train", cls, vid)
                    kf_dir_test = os.path.join(out_root2, split_dir, "test", cls, vid)
                    kf_paths = _list_keyframe_paths(kf_dir_train)
                    if not kf_paths:
                        kf_paths = _list_keyframe_paths(kf_dir_test)
                if not kf_paths:
                    ckpt[abs_path] = "fail:no_keyframes"
                    fail += 1
                    if fail <= 10:
                        print("  [失败] no_keyframes: {} | 路径 {}".format(vid, kf_dir_train), flush=True)
                    continue
                keyframes_bgr = _load_keyframes_bgr(kf_paths, target_n=N_kf2, target_hw=(240, 360))
                if keyframes_bgr.size == 0:
                    ckpt[abs_path] = "fail:load_keyframes"
                    fail += 1
                    if fail <= 10:
                        print("  [失败] load_keyframes: {} | 共 {} 张图".format(vid, len(kf_paths)), flush=True)
                    continue
                feat_conv, feat_lstm = extractor(keyframes_bgr, config=cfg)
                if feat_lstm is None:
                    ckpt[abs_path] = "fail:extractor"
                    fail += 1
                    if fail <= 10:
                        print("  [失败] extractor 返回 None: {}".format(vid), flush=True)
                    continue
                # 按 train/test 输出，供 build_ucf101_anomaly_dataset 使用
                if use_all2:
                    dst_dir = os.path.join(cache_root2, cls, vid)
                else:
                    dst_dir = os.path.join(cache_root2, split_type2, cls, vid)
                os.makedirs(dst_dir, exist_ok=True)
                conv_path = os.path.join(dst_dir, "{}_convlstm.npy".format(vid))
                lstm_path = os.path.join(dst_dir, "{}_lstm.npy".format(vid))
                if feat_conv is not None:
                    np.save(conv_path, feat_conv.astype(np.float32), allow_pickle=False)
                np.save(lstm_path, feat_lstm.astype(np.float32), allow_pickle=False)
                ckpt[abs_path] = "ok"
                done += 1
            except Exception as e:
                err_msg = str(e).strip() or "exception"
                ckpt[abs_path] = "fail:exception:" + err_msg[:200]
                fail += 1
                if fail <= 10:
                    print("  [失败] exception: {} | {}".format(vid, err_msg[:120]), flush=True)
            if i % 50 == 0 or i == len(tasks):
                print("进度 {}/{} (已完成 {} 失败 {})".format(i, len(tasks), done, fail), flush=True)
                with open(ckpt_path, "w", encoding="utf-8") as f:
                    json.dump(ckpt, f, ensure_ascii=False, indent=2)
    else:
        # 多进程（CPU 环境可显著提速；会增加内存占用）
        ctx = mp.get_context("spawn")  # Windows 安全
        with ctx.Pool(processes=int(args.workers), initializer=_worker_init, initargs=(cfg,)) as pool:
            for i, (abs_path, status, msg) in enumerate(pool.imap_unordered(_worker_process_one, tasks, chunksize=1), start=1):
                if status == "ok":
                    ckpt[abs_path] = "ok"
                    done += 1
                else:
                    ckpt[abs_path] = "fail:{}".format(msg)
                    fail += 1
                if i % 50 == 0 or i == len(tasks):
                    print("进度 {}/{} (已完成 {} 失败 {})".format(i, len(tasks), done, fail), flush=True)
                    with open(ckpt_path, "w", encoding="utf-8") as f:
                        json.dump(ckpt, f, ensure_ascii=False, indent=2)

    with open(ckpt_path, "w", encoding="utf-8") as f:
        json.dump(ckpt, f, ensure_ascii=False, indent=2)

    print("完成。成功:", done, "失败:", fail, "checkpoint:", ckpt_path)
    # 失败原因统计（便于排查）
    from collections import Counter
    fail_reasons = Counter()
    for v in ckpt.values():
        if isinstance(v, str) and v.startswith("fail:"):
            reason = v[5:]  # strip "fail:"
            if ":" in reason:
                reason = reason.split(":", 1)[0]  # e.g. "exception" from "exception:msg"
            fail_reasons[reason] += 1
    if fail_reasons:
        print("失败原因统计:", dict(fail_reasons), flush=True)


if __name__ == "__main__":
    main()

