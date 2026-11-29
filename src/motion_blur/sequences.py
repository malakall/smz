"""Проверка соответствия кадров KITTI исходным поездкам."""

import csv
import hashlib
from collections import Counter
from itertools import combinations
from pathlib import Path

from .config import PROJECT_ROOT

RAW_FRAME_MAP = PROJECT_ROOT / "splits/kitti_raw_frames.csv"
RAW_FRAME_MAP_SHA256 = "5a7e7bb84739239715f320b3e1f23222d1d53414ba1a8fa8d105900ae6d216a4"


def read_raw_frames(path: Path = RAW_FRAME_MAP) -> dict[str, tuple[str, str]]:
    if hashlib.sha256(path.read_bytes()).hexdigest() != RAW_FRAME_MAP_SHA256:
        raise ValueError("Raw frame map differs from the verified KITTI devkit")
    with path.open(encoding="utf-8", newline="") as stream:
        rows = list(csv.DictReader(stream))
    frames = {row["frame_id"]: (row["drive"], row["raw_frame"]) for row in rows}
    if (len(rows) != 7481 or set(frames) != {f"{i:06d}" for i in range(7481)}
            or len(set(frames.values())) != len(frames)
            or any(not drive or not frame.isdigit() for drive, frame in frames.values())):
        raise ValueError("Expected the complete one-to-one KITTI raw frame map")
    return frames


def audit_splits(splits: dict, raw_frames: dict) -> dict:
    member_ids = [item for part in splits.values() for item in part]
    if len(member_ids) != len(set(member_ids)) or set(member_ids) != set(raw_frames):
        raise ValueError("Split frame IDs overlap or do not cover the raw frame map")
    counts = {part: Counter(raw_frames[key][0] for key in ids) for part, ids in splits.items()}
    overlaps = {
        f"{left}/{right}": sorted(counts[left].keys() & counts[right].keys())
        for left, right in combinations(splits, 2)
    }
    if any("test" in pair.split("/") and drives for pair, drives in overlaps.items()):
        raise ValueError("Test raw drives must be disjoint from training and validation")
    return {
        "frame_counts": {part: len(ids) for part, ids in splits.items()},
        "frame_intersections": {pair: 0 for pair in overlaps},
        "drive_counts": {part: len(counter) for part, counter in counts.items()},
        "drive_intersections": overlaps,
        "frames_by_test_drive": dict(sorted(counts["test"].items())),
    }
