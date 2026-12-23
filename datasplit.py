"""Deterministic, dependency-free train/val/test assignment shared by all scripts.

The split depends only on the sample id, so every method (TF-IDF, CNN variants,
seeds) sees exactly the same test set.
"""
import hashlib

TRAIN_END = 0.70
VAL_END = 0.85


def split_of(sid, train_end=TRAIN_END, val_end=VAL_END):
    """Return 0 (train), 1 (val) or 2 (test)."""
    h = int(hashlib.md5(str(sid).encode("utf-8")).hexdigest()[:8], 16) / 0x100000000
    if h < train_end:
        return 0
    if h < val_end:
        return 1
    return 2


def split_ids(ids):
    return [split_of(i) for i in ids]
