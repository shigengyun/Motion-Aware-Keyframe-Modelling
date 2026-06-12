# -*- coding: utf-8 -*-
"""
UCF-101 official train/test split helpers.

Reads the official split files (trainlist01.txt ... testlist03.txt,
downloadable from https://www.crcv.ucf.edu/data/UCF101.php) and resolves
each entry to an absolute video path under ``dataset.root``.

Config keys (see config/ucf101_keyframe_config.yaml):
    dataset.root       directory with one sub-directory per action class
    dataset.split_dir  directory containing the official split txt files
"""
from __future__ import absolute_import, division, print_function

import os
from typing import Any, Dict, List, Optional, Tuple

# (abs_path, class_name, video_id)
VideoItem = Tuple[str, str, str]


def _dataset_cfg(config: Optional[Dict[str, Any]]) -> Dict[str, Any]:
    if config is None:
        from config.load_config import load_ucf101_keyframe_config

        config = load_ucf101_keyframe_config()
    return config.get("dataset") or {}


def _resolve_roots(config: Optional[Dict[str, Any]]) -> Tuple[str, str]:
    dcfg = _dataset_cfg(config)
    root = dcfg.get("root")
    if not root:
        raise ValueError("dataset.root is not set in the config file")
    root = os.path.normpath(os.path.expanduser(str(root)))

    split_dir = dcfg.get("split_dir")
    if split_dir:
        split_dir = os.path.normpath(os.path.expanduser(str(split_dir)))
    else:
        # Common layouts: <root>/../ucfTrainTestlist or split files next to root
        for candidate in (
            os.path.join(os.path.dirname(root), "ucfTrainTestlist"),
            os.path.join(root, "ucfTrainTestlist"),
            os.path.dirname(root),
        ):
            if os.path.isfile(os.path.join(candidate, "trainlist01.txt")):
                split_dir = candidate
                break
        else:
            raise ValueError(
                "dataset.split_dir is not set and the official split files "
                "could not be located near dataset.root ({})".format(root)
            )
    return root, split_dir


def parse_split_file(list_path: str, video_root: str) -> List[VideoItem]:
    """
    Parse one official split file. Lines look like
    ``ApplyEyeMakeup/v_ApplyEyeMakeup_g08_c01.avi 1`` (train lists carry a
    trailing class label, test lists do not).
    """
    items: List[VideoItem] = []
    if not os.path.isfile(list_path):
        return items
    with open(list_path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            rel = line.split()[0].replace("\\", "/")
            if "/" in rel:
                class_name, filename = rel.split("/", 1)
            else:
                class_name, filename = "", rel
            video_id = os.path.splitext(os.path.basename(filename))[0]
            abs_path = os.path.normpath(os.path.join(video_root, *rel.split("/")))
            items.append((abs_path, class_name, video_id))
    return items


def load_ucf101_splits_from_config(
    config: Optional[Dict[str, Any]] = None,
) -> Dict[int, Tuple[List[VideoItem], List[VideoItem]]]:
    """
    Return ``{split_id: (train_items, test_items)}`` for every official
    split file found (split ids 1/2/3).
    """
    video_root, split_dir = _resolve_roots(config)
    splits: Dict[int, Tuple[List[VideoItem], List[VideoItem]]] = {}
    for split_id in (1, 2, 3):
        train_path = os.path.join(split_dir, "trainlist{:02d}.txt".format(split_id))
        test_path = os.path.join(split_dir, "testlist{:02d}.txt".format(split_id))
        if not os.path.isfile(train_path) and not os.path.isfile(test_path):
            continue
        splits[split_id] = (
            parse_split_file(train_path, video_root),
            parse_split_file(test_path, video_root),
        )
    if not splits:
        raise FileNotFoundError(
            "No official split files (trainlist01.txt ...) found in {}".format(split_dir)
        )
    return splits


def get_all_video_paths_with_meta(
    config: Optional[Dict[str, Any]] = None,
    split_id: int = 1,
) -> List[Tuple[str, str, str, str]]:
    """
    Return ``[(abs_path, split_type, class_name, video_id)]`` for one split,
    where ``split_type`` is "train" or "test".
    """
    splits = load_ucf101_splits_from_config(config)
    if split_id not in splits:
        raise ValueError("Split {} not found (available: {})".format(split_id, sorted(splits)))
    train_items, test_items = splits[split_id]
    out = [(p, "train", c, v) for p, c, v in train_items]
    out.extend((p, "test", c, v) for p, c, v in test_items)
    return out


def get_all_unique_videos(
    config: Optional[Dict[str, Any]] = None,
) -> List[VideoItem]:
    """
    Return every unique video across all available splits as
    ``[(abs_path, class_name, video_id)]`` (order-stable, deduplicated).
    """
    splits = load_ucf101_splits_from_config(config)
    seen = set()
    out: List[VideoItem] = []
    for split_id in sorted(splits):
        for items in splits[split_id]:
            for abs_path, class_name, video_id in items:
                if abs_path in seen:
                    continue
                seen.add(abs_path)
                out.append((abs_path, class_name, video_id))
    return out


__all__ = [
    "parse_split_file",
    "load_ucf101_splits_from_config",
    "get_all_video_paths_with_meta",
    "get_all_unique_videos",
]
