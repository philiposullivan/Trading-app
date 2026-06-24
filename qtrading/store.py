"""Tiny CSV store so every data path appends rows in the same schema."""

from __future__ import annotations

import csv
from qtrading import config
from qtrading.features import ALL_COLUMNS


def append_rows(rows, path=None):
    if not rows:
        return 0
    path = path or config.TRAINING_CSV
    is_new = not path.exists()
    with open(path, "a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=ALL_COLUMNS, extrasaction="ignore")
        if is_new:
            writer.writeheader()
        for r in rows:
            writer.writerow(r)
    return len(rows)


def count_rows(path=None):
    path = path or config.TRAINING_CSV
    if not path.exists():
        return 0
    with open(path, "r", encoding="utf-8") as f:
        return max(0, sum(1 for _ in f) - 1)
