"""Сверка списков кадров и исходных поездок по KITTI devkit."""

import argparse
import csv
import hashlib
from pathlib import Path
from zipfile import ZipFile

from motion_blur.config import PROJECT_ROOT, write_json
from motion_blur.data import read_ids, split_frames
from motion_blur.sequences import RAW_FRAME_MAP, audit_splits, read_raw_frames

DEVKIT_URL = "https://s3.eu-central-1.amazonaws.com/avg-kitti/devkit_object.zip"


def mapping_from_devkit(devkit: Path) -> tuple[dict, dict]:
    with ZipFile(devkit) as archive:
        mapping = archive.read("mapping/train_mapping.txt")
        randomization = archive.read("mapping/train_rand.txt")
    lines = mapping.decode().splitlines()
    order = [int(value) for value in randomization.decode().replace(",", " ").split()]
    if len(lines) != 7481 or sorted(order) != list(range(1, 7482)):
        raise ValueError("Unexpected KITTI mapping or permutation")
    frames = {}
    for index, line_number in enumerate(order):
        _, drive, raw_frame = lines[line_number - 1].split()
        frames[f"{index:06d}"] = (drive, raw_frame)
    return frames, {
        "url": DEVKIT_URL,
        "devkit_sha256": hashlib.sha256(devkit.read_bytes()).hexdigest(),
        "train_mapping_sha256": hashlib.sha256(mapping).hexdigest(),
        "train_rand_sha256": hashlib.sha256(randomization).hexdigest(),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--devkit", type=Path, help="Сверить карту с официальным архивом")
    parser.add_argument("--output", type=Path, default=Path("artifacts/split_audit"))
    args = parser.parse_args()
    frames = read_raw_frames()
    source = {"url": DEVKIT_URL}
    if args.devkit:
        original, source = mapping_from_devkit(args.devkit)
        if frames != original:
            raise ValueError("Bundled mapping differs from the official devkit")
    root = PROJECT_ROOT / "splits"
    splits = split_frames(read_ids(root / "chen_train.txt"), read_ids(root / "chen_test.txt"), 0.1, 0)
    report = audit_splits(splits, frames)
    report["source"] = source
    report["raw_frame_map_sha256"] = hashlib.sha256(RAW_FRAME_MAP.read_bytes()).hexdigest()
    report["split_policy"] = {"validation_fraction": 0.1, "seed": 0}
    args.output.mkdir(parents=True, exist_ok=True)
    for name, keys in splits.items():
        (args.output / f"{name}.txt").write_text("\n".join(keys) + "\n", encoding="utf-8")
    with (args.output / "membership.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(("split", "frame_id", "drive", "raw_frame"))
        for name, keys in splits.items():
            writer.writerows((name, key, *frames[key]) for key in keys)
    write_json(args.output / "audit.json", report)
    print(report["frame_counts"], report["drive_counts"])


if __name__ == "__main__":
    main()
