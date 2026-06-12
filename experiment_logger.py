# -*- coding: utf-8 -*-
"""Minimal experiment logger: one timestamped JSON file per run."""
from __future__ import absolute_import, division, print_function

import json
import os
from datetime import datetime
from typing import Any, Dict


def write_experiment_log(log_dir: str, log_name: str, payload: Dict[str, Any]) -> str:
    """
    Write ``payload`` (plus a timestamp) to
    ``<log_dir>/<log_name>_<YYYYmmdd_HHMMSS>.json`` and return the path.
    """
    os.makedirs(log_dir, exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    path = os.path.join(log_dir, "{}_{}.json".format(log_name, stamp))
    record = {"timestamp": datetime.now().isoformat()}
    record.update(payload)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(record, f, ensure_ascii=False, indent=2, default=str)
    return path


__all__ = ["write_experiment_log"]
