# -*- coding: utf-8 -*-
"""
批量关键帧提取：按 UCF-101 官方切分遍历视频，按 train/test/类别保存关键帧与特征，支持断点续跑与提取日志。
支持 --workers N 多进程并行，显著缩短总耗时。
"""
from __future__ import absolute_import, division, print_function

import json
import os
import sys
import time
from datetime import datetime
from multiprocessing import Pool
from typing import Any, Callable, Dict, List, Optional, Tuple

# 确保项目根在 path 中
_SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
if _SCRIPT_DIR not in sys.path:
    sys.path.insert(0, _SCRIPT_DIR)

import numpy as np

from config.load_config import load_ucf101_keyframe_config
from ucf101_splits import get_all_video_paths_with_meta, get_all_unique_videos
from ucf101_keyframe import extract_keyframes_ucf101
from experiment_logger import write_experiment_log


def _load_videos_from_explicit_splits(
    dataset_root: str,
    train_list_path: str,
    test_list_path: str,
) -> List[Tuple[str, str, str, str]]:
    """
    从显式 train/test 列表文件加载视频，返回:
      (abs_path, split_type, class_name, video_id)
    列表每行格式与 UCF 一致: ClassName/video.mp4 (可带末尾标签数字)
    """
    root = os.path.normpath(os.path.expanduser(dataset_root))

    def _parse_one(list_path: str, split_type: str) -> List[Tuple[str, str, str, str]]:
        out = []
        if not os.path.isfile(list_path):
            return out
        with open(list_path, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                rel = line.split()[0]
                if "/" in rel:
                    class_name, filename = rel.split("/", 1)
                else:
                    class_name, filename = "", rel
                abs_path = os.path.normpath(os.path.join(root, "videos", rel))
                video_id = os.path.splitext(filename)[0]
                out.append((abs_path, split_type, class_name, video_id))
        return out

    return _parse_one(train_list_path, "train") + _parse_one(test_list_path, "test")


def _process_one_video(args: Tuple) -> Tuple[str, str, Any]:
    """
    单视频提取（供多进程调用，需可 pickle）。
    返回 (abs_path, "ok"|"fail", num_kf或error_msg)
    """
    abs_path, out_dir, N_kf, config, save_features, video_id, input_mode = args
    try:
        feature_extractor = None
        if save_features:
            try:
                from vgg_feature_extract import build_vgg_feature_extractor
                feature_extractor = build_vgg_feature_extractor(config=config)
            except Exception:
                pass
        keyframes_np, saved_paths, feats = extract_keyframes_ucf101(
            video_path=abs_path,
            N_kf=N_kf,
            output_dir=out_dir,
            save_features=save_features and feature_extractor is not None,
            config=config,
            feature_extractor=feature_extractor,
            input_mode=input_mode,
        )
        n_kf = int(keyframes_np.shape[0]) if keyframes_np is not None else 0
        if save_features and feature_extractor is not None and feats and feats[0] is not None:
            feat_conv, feat_lstm = feats
            base = os.path.join(out_dir, video_id)
            if feat_conv is not None:
                np.save(base + "_convlstm.npy", feat_conv)
            if feat_lstm is not None:
                np.save(base + "_lstm.npy", feat_lstm)
        return (abs_path, "ok", n_kf)
    except Exception as e:
        return (abs_path, "fail", str(e))


def load_checkpoint(checkpoint_path: str) -> Dict[str, str]:
    """读取断点：{ video_abs_path: "success" | "fail" }"""
    if not os.path.isfile(checkpoint_path):
        return {}
    try:
        with open(checkpoint_path, "r", encoding="utf-8") as f:
            return json.load(f)
    except Exception:
        return {}


def save_checkpoint(checkpoint_path: str, state: Dict[str, str]) -> None:
    os.makedirs(os.path.dirname(checkpoint_path) or ".", exist_ok=True)
    with open(checkpoint_path, "w", encoding="utf-8") as f:
        json.dump(state, f, ensure_ascii=False, indent=2)


def batch_extract(
    config: Optional[Dict[str, Any]] = None,
    split_id: int = 1,
    N_kf: Optional[int] = None,
    output_root: Optional[str] = None,
    classes_filter: Optional[List[str]] = None,
    save_by_split_and_class: bool = True,
    checkpoint_path: Optional[str] = None,
    extract_log_path: Optional[str] = None,
    save_features: bool = True,
    feature_extractor: Optional[Callable] = None,
    workers: int = 1,
    input_mode: str = "template",
    explicit_videos: Optional[List[Tuple[str, str, str, str]]] = None,
) -> Tuple[Dict[str, int], List[str], List[Tuple[str, str]]]:
    """
    批量提取关键帧（及可选特征），按 train/test/类别保存，断点续跑，写提取日志。
    workers>1 时多进程并行，可显著缩短总时间（建议 4，与 CPU 核数相当）。
    
    当 split_id == "all" 时，提取所有 split (1/2/3) 的唯一视频，输出到 all/class/video_id/。
    否则按指定 split 提取，输出到 split{id}/train|test/class/video_id/。
    
    返回：(统计字典, 成功路径列表, 失败列表 (path, error_msg))
    """
    cfg = config or load_ucf101_keyframe_config()
    bcfg = cfg.get("batch") or {}
    if output_root is None:
        output_root = os.path.expanduser(bcfg.get("output_root", "output/ucf101_keyframes"))
    # 按 output_root + N_kf 使用独立 checkpoint，避免不同帧数/方法互相干扰
    if checkpoint_path is None:
        default_ckpt = bcfg.get("checkpoint_file", "output/extract_checkpoint.json")
        if output_root and N_kf is not None:
            split_tag = "all" if split_id == "all" else "split{}".format(split_id)
            base = os.path.join(output_root, "checkpoint_{}_{}.json".format(split_tag, N_kf))
            checkpoint_path = base
        else:
            checkpoint_path = default_ckpt
    if extract_log_path is None:
        extract_log_path = bcfg.get("extract_log_file", "output/extract_log.txt")
    if N_kf is None:
        N_kf = int((cfg.get("keyframe_selection") or {}).get("default_N_kf", 20))
    input_mode = (input_mode or "template").lower()

    # 支持显式 split 文件入口（例如 Dismantling12）
    is_all_mode = (split_id == "all" or str(split_id).lower() == "all")
    if explicit_videos is not None:
        videos = list(explicit_videos)
        is_all_mode = False
    elif is_all_mode:
        unique_videos = get_all_unique_videos(config=cfg)
        videos = [(abs_path, None, class_name, video_id) for abs_path, class_name, video_id in unique_videos]
    else:
        videos = get_all_video_paths_with_meta(config=cfg, split_id=split_id)

    # 仅处理指定类别（4 类实验用，避免扫 101 类导致大量“文件不存在”）
    if classes_filter:
        classes_set = set(c.strip() for c in classes_filter if c.strip())
        if classes_set:
            videos = [v for v in videos if v[2] in classes_set]
            print("仅处理 {} 类，共 {} 个视频".format(len(classes_set), len(videos)), flush=True)
    
    if not videos:
        return {"total": 0, "success": 0, "fail": 0, "skip": 0}, [], []

    run_start = time.time()
    checkpoint = load_checkpoint(checkpoint_path)
    log_dir = os.path.dirname(extract_log_path) or "."
    os.makedirs(log_dir, exist_ok=True)
    log_lines = []
    success_paths = []
    fail_list = []
    stats = {"total": len(videos), "success": 0, "fail": 0, "skip": 0}

    total = len(videos)
    first_fail_printed = False

    # 先处理“文件不存在”和“已成功跳过”，并收集待处理任务
    todo_tasks = []  # (abs_path, out_dir, N_kf, config, save_features, video_id, input_mode)
    for idx, (abs_path, split_type, class_name, video_id) in enumerate(videos, start=1):
        if not os.path.isfile(abs_path):
            checkpoint[abs_path] = "fail"
            fail_list.append((abs_path, "文件不存在"))
            stats["fail"] += 1
            log_lines.append("[FAIL] {} | 文件不存在".format(abs_path))
            if not first_fail_printed:
                print("[FAIL] 文件不存在: {}".format(abs_path), flush=True)
                first_fail_printed = True
            save_checkpoint(checkpoint_path, checkpoint)
            continue
        if checkpoint.get(abs_path) == "success":
            stats["skip"] += 1
            log_lines.append("[SKIP] {} | 已成功".format(abs_path))
            continue
        if is_all_mode:
            # 全量模式：输出到 all/class/video_id/
            out_dir = os.path.join(output_root, "all", class_name, video_id)
        elif save_by_split_and_class:
            # 为支持 5/10/20 帧不同版本，在 split 目录名后增加 _N_kf 后缀：
            # 例如 split1_5, split1_10, split1_20
            split_tag = "split{}".format(split_id)
            if N_kf is not None:
                split_tag = "{}_{}".format(split_tag, N_kf)
            out_dir = os.path.join(output_root, split_tag, split_type, class_name, video_id)
        else:
            split_tag = "split{}".format(split_id)
            if N_kf is not None:
                split_tag = "{}_{}".format(split_tag, N_kf)
            out_dir = os.path.join(output_root, split_tag, video_id)
        todo_tasks.append((abs_path, out_dir, N_kf, cfg, save_features, video_id, input_mode))

    num_todo = len(todo_tasks)
    print("已加载 {} 个视频，待处理 {} 个（跳过/失败 {}），Workers={} ...".format(
        total, num_todo, total - num_todo, workers), flush=True)

    if num_todo == 0:
        # 仅写日志并返回
        with open(extract_log_path, "w", encoding="utf-8") as f:
            f.write("批量关键帧提取日志 | {}\n".format(datetime.now().isoformat()))
            f.write("split_id={} N_kf={} output_root={}\n".format(split_id, N_kf, output_root))
            f.write("统计: total={} success={} fail={} skip={}\n\n".format(
                stats["total"], stats["success"], stats["fail"], stats["skip"]))
            for line in log_lines:
                f.write(line + "\n")
        return stats, success_paths, fail_list

    done_count = 0
    if workers <= 1:
        # 单进程：沿用原逻辑（可复用主进程已加载的 feature_extractor）
        for (abs_path, out_dir, _n_kf, _cfg, _sf, video_id, input_mode_single) in todo_tasks:
            try:
                keyframes_np, saved_paths, feats = extract_keyframes_ucf101(
                    video_path=abs_path,
                    N_kf=N_kf,
                    output_dir=out_dir,
                    save_features=save_features and feature_extractor is not None,
                    config=cfg,
                    feature_extractor=feature_extractor,
                    input_mode=input_mode_single,
                )
                if save_features and feature_extractor is not None and feats and feats[0] is not None:
                    feat_conv, feat_lstm = feats
                    base = os.path.join(out_dir, video_id)
                    if feat_conv is not None:
                        np.save(base + "_convlstm.npy", feat_conv)
                    if feat_lstm is not None:
                        np.save(base + "_lstm.npy", feat_lstm)
                checkpoint[abs_path] = "success"
                stats["success"] += 1
                success_paths.append(abs_path)
                log_lines.append("[OK] {} | 关键帧数 {}".format(abs_path, keyframes_np.shape[0]))
            except Exception as e:
                checkpoint[abs_path] = "fail"
                stats["fail"] += 1
                fail_list.append((abs_path, str(e)))
                log_lines.append("[FAIL] {} | {}".format(abs_path, str(e)))
                if not first_fail_printed:
                    print("[FAIL] 提取异常（首个）: {} | {}".format(abs_path, str(e)), flush=True)
                    first_fail_printed = True
            save_checkpoint(checkpoint_path, checkpoint)
            done_count += 1
            if done_count % 50 == 0 or done_count == num_todo:
                print("进度 {}/{} (成功 {} 失败 {} 跳过 {})".format(
                    done_count + total - num_todo, total, stats["success"], stats["fail"], stats["skip"]), flush=True)
    else:
        # 多进程：每个子进程自己建 feature_extractor（若 save_features）
        with Pool(processes=workers) as pool:
            for result in pool.imap_unordered(_process_one_video, todo_tasks):
                abs_path, status, extra = result
                if status == "ok":
                    checkpoint[abs_path] = "success"
                    stats["success"] += 1
                    success_paths.append(abs_path)
                    log_lines.append("[OK] {} | 关键帧数 {}".format(abs_path, extra))
                else:
                    checkpoint[abs_path] = "fail"
                    stats["fail"] += 1
                    fail_list.append((abs_path, extra))
                    log_lines.append("[FAIL] {} | {}".format(abs_path, extra))
                    if not first_fail_printed:
                        print("[FAIL] 提取异常（首个）: {} | {}".format(abs_path, extra), flush=True)
                        first_fail_printed = True
                save_checkpoint(checkpoint_path, checkpoint)
                done_count += 1
                if done_count % 100 == 0 or done_count == num_todo:
                    print("进度 {}/{} (成功 {} 失败 {} 跳过 {})".format(
                        done_count + total - num_todo, total, stats["success"], stats["fail"], stats["skip"]), flush=True)

    # 写提取日志
    with open(extract_log_path, "w", encoding="utf-8") as f:
        f.write("批量关键帧提取日志 | {}\n".format(datetime.now().isoformat()))
        f.write("split_id={} N_kf={} output_root={}\n".format(split_id, N_kf, output_root))
        f.write("统计: total={} success={} fail={} skip={}\n\n".format(
            stats["total"], stats["success"], stats["fail"], stats["skip"]))
        for line in log_lines:
            f.write(line + "\n")

    # 实验可追溯：记录本次运行时间到实验日志目录
    runtime_seconds = time.time() - run_start
    log_dir = bcfg.get("experiment_log_dir", "output/experiment_logs")
    if log_dir:
        os.makedirs(log_dir, exist_ok=True)
        finish_name = "batch_extract_all_finish_{}.json" if is_all_mode else "batch_extract_split{}_finish_{}.json"
        finish_path = os.path.join(
            log_dir,
            finish_name.format(split_id if not is_all_mode else "", datetime.now().strftime("%Y%m%d_%H%M%S")),
        )
        with open(finish_path, "w", encoding="utf-8") as f:
            json.dump({
                "split_id": split_id,
                "N_kf": N_kf,
                "runtime_seconds": runtime_seconds,
                "stats": stats,
            }, f, ensure_ascii=False, indent=2)

    return stats, success_paths, fail_list


def main():
    import argparse
    parser = argparse.ArgumentParser(description="UCF-101 批量关键帧提取（含断点续跑与日志）")
    parser.add_argument("--config", type=str, default=None, help="配置文件路径")
    parser.add_argument("--split", type=str, default="1", help="官方切分 ID (1/2/3) 或 'all'（全量提取到 all/class/video_id/）")
    parser.add_argument("--N_kf", type=int, default=None, help="目标关键帧数")
    parser.add_argument("--output", type=str, default=None, help="输出根目录")
    parser.add_argument(
        "--input_mode",
        type=str,
        default="template",
        choices=["template", "random", "full", "uniform", "tsn", "oftemplate"],
        help="关键帧选择模式: template=动作模板(默认), random=随机抽帧, uniform/full=全视频等间隔到 N_kf, tsn=3段均分后每段固定配额采样",
    )
    parser.add_argument("--no-features", action="store_true", help="不提取并保存 VGG 特征（推荐：先抽关键帧，再单独提特征，避免 OOM）")
    parser.add_argument("--no-split-class-dir", action="store_true", help="不按 train/test/类别分子目录（仅对非 all 模式有效）")
    parser.add_argument("--classes", type=str, default=None, help="仅处理指定类别，逗号分隔，如 Hammering,CuttingInKitchen,Mixing,MoppingFloor；不传则用 config.dataset.classes 或全部")
    parser.add_argument("--workers", type=int, default=1, help="并行进程数，建议 1（多进程易 OOM）")
    parser.add_argument("--dataset_root", type=str, default=None, help="显式数据集根目录（用于非 UCF 入口，例如 Dismantling12）")
    parser.add_argument("--train_list", type=str, default=None, help="显式 train 列表文件路径（与 --dataset_root 配合）")
    parser.add_argument("--test_list", type=str, default=None, help="显式 test 列表文件路径（与 --dataset_root 配合）")
    parser.add_argument("--dataset_tag", type=str, default="ucf101", help="输出目录前缀标签，如 ucf101 / dismantling12")
    args = parser.parse_args()
    
    # 解析 split：支持 "all" 或数字
    if args.split.lower() == "all":
        split_id = "all"
    else:
        try:
            split_id = int(args.split)
        except ValueError:
            raise ValueError("--split 必须是 1/2/3 或 'all'")

    config = load_ucf101_keyframe_config(args.config) if args.config else load_ucf101_keyframe_config()

    explicit_videos = None
    use_explicit_splits = bool(args.dataset_root and args.train_list and args.test_list)
    if use_explicit_splits:
        explicit_videos = _load_videos_from_explicit_splits(
            dataset_root=args.dataset_root,
            train_list_path=args.train_list,
            test_list_path=args.test_list,
        )
        split_id = 1

    # 类别过滤：优先用 --classes，否则用 config.dataset.classes
    classes_filter = None
    if args.classes:
        classes_filter = [c.strip() for c in args.classes.split(",") if c.strip()]
    elif (not use_explicit_splits) and (config.get("dataset") or {}).get("classes"):
        classes_filter = list((config.get("dataset") or {}).get("classes", []))

    log_dir = (config.get("batch") or {}).get("experiment_log_dir", "output/experiment_logs")
    log_name = "batch_extract_all" if split_id == "all" else "batch_extract_split{}".format(split_id)
    input_mode = "full" if (args.input_mode or "").lower() == "uniform" else args.input_mode
    output_root = args.output or (config.get("batch") or {}).get("output_root")
    if args.output is None and args.dataset_tag:
        output_root = os.path.join("output", "{}_{}".format(args.dataset_tag.lower(), args.input_mode.lower()))

    write_experiment_log(
        log_dir,
        log_name,
        {
            "split_id": split_id,
            "N_kf": args.N_kf or (config.get("keyframe_selection") or {}).get("default_N_kf"),
            "output_root": output_root,
            "save_features": not args.no_features,
            "save_by_split_and_class": not args.no_split_class_dir and split_id != "all",
            "input_mode": input_mode,
            "use_explicit_splits": use_explicit_splits,
        },
    )

    # 若需特征，延迟导入 VGG 以兼容 TF1
    feature_extractor = None
    if not args.no_features:
        try:
            from vgg_feature_extract import build_vgg_feature_extractor
            feature_extractor = build_vgg_feature_extractor(config=config)
        except Exception as e:
            print("VGG 特征提取器加载失败，将仅提取关键帧: {}".format(e))

    stats, success_paths, fail_list = batch_extract(
        config=config,
        split_id=split_id,
        N_kf=args.N_kf,
        output_root=output_root,
        classes_filter=classes_filter,
        save_by_split_and_class=not args.no_split_class_dir and split_id != "all",
        save_features=not args.no_features,
        feature_extractor=feature_extractor,
        input_mode=input_mode,
        workers=args.workers,
        explicit_videos=explicit_videos,
    )
    print("统计:", stats)
    print("失败数:", len(fail_list))
    if fail_list:
        for path, msg in fail_list[:5]:
            print("  ", path, "|", msg)


if __name__ == "__main__":
    main()
