"""Проверка разметки KITTI и воспроизведение обучающего пула P2."""

import argparse
import tempfile
from collections import Counter
from pathlib import Path
from zipfile import ZipFile

import numpy as np

from motion_blur.blur import build_length_pool
from motion_blur.config import PROJECT_ROOT, write_json
from motion_blur.data import read_focal, read_ids, read_labels, split_frames
from motion_blur.pipeline import file_hash


def extract_annotations(archive_path: Path, source: Path, folder: str) -> None:
    destination = source / "training" / folder
    destination.mkdir(parents=True, exist_ok=True)
    with ZipFile(archive_path) as archive:
        for index in range(7481):
            name = f"{index:06d}.txt"
            (destination / name).write_bytes(archive.read(f"training/{folder}/{name}"))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--labels", required=True, type=Path, help="Официальный архив data_object_label_2.zip")
    parser.add_argument("--calib", required=True, type=Path, help="Официальный архив data_object_calib.zip")
    parser.add_argument("--output", default=Path("artifacts/kitti_annotation_audit.json"), type=Path)
    args = parser.parse_args()
    original = PROJECT_ROOT / "splits"
    splits = split_frames(read_ids(original / "chen_train.txt"), read_ids(original / "chen_test.txt"), 0.1, 0)
    exclusions = []
    label_counts = {}
    with tempfile.TemporaryDirectory(prefix="kitti_annotation_audit_") as directory:
        source = Path(directory)
        extract_annotations(args.labels, source, "label_2")
        extract_annotations(args.calib, source, "calib")
        for split, ids in splits.items():
            counts = Counter(frames=0, annotations=0, vehicle_annotations=0, evaluable=0, vehicle_without_blur_depth=0)
            for key in ids:
                read_focal(source / "training/calib" / f"{key}.txt")
                objects = read_labels(source / "training/label_2" / f"{key}.txt")
                counts.update(frames=1, annotations=len(objects),
                              vehicle_annotations=sum(obj.is_vehicle for obj in objects),
                              evaluable=sum(obj.evaluable for obj in objects))
                for obj in objects:
                    if obj.is_vehicle and not obj.has_blur_depth:
                        assert obj.ignored and not obj.evaluable
                        counts["vehicle_without_blur_depth"] += 1
                        exclusions.append({"split": split, "frame_id": key, "line": obj.index + 1,
                                           "kind": obj.kind, "Z": obj.depth,
                                           "truncation": obj.truncation, "ignore_box_retained": obj.ignored})
            label_counts[split] = dict(counts)
        path = source / "length_pool.npy"
        pool = build_length_pool(source, splits["train"], path, seed=0, samples_per_object=8)
        counts = label_counts["train"]
        assert len(pool) == 8 * (counts["vehicle_annotations"] - counts["vehicle_without_blur_depth"])
        result = {"scope": "Official KITTI annotations/calibration and train-only P2 pool; no detector measurements",
                  "scientific_result": False,
                  "sources": {"labels_sha256": file_hash(args.labels), "calib_sha256": file_hash(args.calib)},
                  "split_counts": label_counts, "retained_ignored_nonpositive_Z": exclusions,
                  "p2_train_pool": {"count": len(pool), "min": int(pool.min()), "max": int(pool.max()),
                                    "no_op_lengths": int(np.count_nonzero(pool < 2)), "sha256": file_hash(path)}}
    write_json(args.output, result)
    print(args.output)


if __name__ == "__main__":
    main()
