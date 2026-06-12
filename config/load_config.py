# -*- coding: utf-8 -*-
"""
Load the YAML configuration shared by the keyframe-extraction / feature pipelines.

Search order (first existing file wins):
1. Explicit path passed by the caller
2. <project_root>/config/ucf101_keyframe_config.yaml
3. <project_root>/ucf101_keyframe_config.yaml

Returns an empty dict when no config file is found, so every consumer can
fall back to its built-in defaults.
"""
from __future__ import absolute_import, division, print_function

import os
from typing import Any, Dict, Optional

_CONFIG_DIR = os.path.dirname(os.path.abspath(__file__))
_PROJECT_ROOT = os.path.dirname(_CONFIG_DIR)

DEFAULT_CONFIG_NAME = "ucf101_keyframe_config.yaml"


def _candidate_paths(explicit_path: Optional[str] = None):
    if explicit_path:
        yield os.path.normpath(os.path.abspath(os.path.expanduser(explicit_path)))
    yield os.path.join(_CONFIG_DIR, DEFAULT_CONFIG_NAME)
    yield os.path.join(_PROJECT_ROOT, DEFAULT_CONFIG_NAME)


def load_ucf101_keyframe_config(path: Optional[str] = None) -> Dict[str, Any]:
    """Load the pipeline YAML config as a plain dict ({} when not found)."""
    try:
        import yaml
    except ImportError as e:
        raise ImportError(
            "PyYAML is required to load the config file: pip install pyyaml"
        ) from e

    for candidate in _candidate_paths(path):
        if os.path.isfile(candidate):
            with open(candidate, "r", encoding="utf-8") as f:
                cfg = yaml.safe_load(f) or {}
            if not isinstance(cfg, dict):
                raise ValueError("Config file must contain a YAML mapping: {}".format(candidate))
            return cfg

    if path:
        raise FileNotFoundError("Config file not found: {}".format(path))
    return {}


__all__ = ["load_ucf101_keyframe_config", "DEFAULT_CONFIG_NAME"]
