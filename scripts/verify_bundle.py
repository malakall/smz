"""Повторный расчёт метрик и примеры размытия."""

import argparse
import json
from pathlib import Path
from unittest.mock import patch

import numpy as np

from motion_blur.blur import blur_length, build_length_pool, global_motion_blur, local_motion_blur
from motion_blur.config import write_json
from motion_blur.data import KittiObject, read_labels
from motion_blur.metrics import box_iou, evaluate_frame, summarize_frames
from motion_blur.pipeline import file_hash
from motion_blur.report import generate_report
from motion_blur.statistics import analyze_experiment
from motion_blur.training import _dataset_class


def read_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def replay(input_dir: Path, saved: Path) -> dict:
    labels = input_dir / "kitti/training/label_2"
    names = sorted((saved / "evaluations").rglob("predictions.json"))
    if not names:
        raise ValueError("No saved detections found")
    checks = []
    for path in names:
        raw = read_json(path)
        if raw["status"] != "synthetic_smoke":
            raise ValueError("This evidence script expects the bundled synthetic demonstration")
        for iou in (0.5, 0.7):
            result = read_json(path.with_name(f"metrics_iou{iou:g}.json"))
            rows = []
            for entry in raw["predictions"]:
                key = entry["frame_id"]
                objects = read_labels(labels / f"{key}.txt")
                args = (objects, entry["boxes"], entry["scores"])
                primary = evaluate_frame(*args, iou_threshold=iou)
                low = evaluate_frame(*args, iou_threshold=iou, confidence_threshold=0.001)
                rows.append({**primary, "ap_ranked": low["ranked"], "frame_id": key})
            summary = summarize_frames(rows)
            if iou == 0.7:
                summary["AP70"] = summary.pop("AP50")
            if rows != result["frames"] or summary != result["summary"]:
                raise ValueError(f"Metric replay does not match the bundle: {path}, {iou=}")
            checks.append({"method": result["method"], "seed": result["seed"],
                           "speed_kmh": result["speed_kmh"], "exposure_ms": result["exposure_ms"],
                           "iou": iou, "frames": len(rows)})
    return {"status": "passed", "matched_files": len(checks), "evaluations": checks}


def check_p2(input_dir: Path, saved: Path, output: Path) -> dict:
    prepared = saved / "prepared"
    metadata = read_json(prepared / "length_pool.json")
    train = (prepared / "splits/train.txt").read_text().split()
    val = (prepared / "splits/val.txt").read_text().split()
    test = (prepared / "splits/test.txt").read_text().split()
    assert metadata["frame_ids"] == train
    assert not (set(train) & (set(val) | set(test)) or set(val) & set(test))
    rebuilt = build_length_pool(input_dir / "kitti", train, output / "reconstructed/length_pool.npy",
                                seed=metadata["seed"], samples_per_object=metadata["samples_per_object"])
    path = prepared / "length_pool.npy"
    assert np.array_equal(rebuilt, np.load(path, allow_pickle=False))
    runs = list((saved / "training/P2").rglob("experiment.json"))
    assert len(runs) == 1 and read_json(runs[0])["length_pool_sha256"] == file_hash(path)

    class Dataset:
        def __init__(self, **options):
            self.augment = options["augment"]

    dataset = _dataset_class(Dataset)(
        blur_method="P2", kitti_root=input_dir / "kitti", blur_seed=2, length_pool=rebuilt, augment=True
    )
    rng = np.random.default_rng(2)
    assert rng.random() < 0.5
    expected_length = int(rng.choice(rebuilt))
    image = np.full((12, 16, 3), 120, dtype=np.uint8)
    with patch("motion_blur.blur.global_motion_blur", wraps=global_motion_blur) as applied:
        dataset._augment_original(image, train[0])
        assert applied.call_count == 1 and applied.call_args.args[1] == expected_length
    return {"status": "passed", "frame_ids": train, "validation_ids": val, "test_ids": test,
            "pool_size": len(rebuilt), "pool_sha256": file_hash(path), "p2_selected_length": expected_length}


def metric_examples(output: Path) -> None:
    annotations = output / "examples/label_2"
    annotations.mkdir(parents=True, exist_ok=True)
    car = "Car 0 0 0 10 10 40 40 1.5 1.6 4.2 0 0 10 0\n"
    small = "DontCare -1 -1 -10 10 10 40 40 -1 -1 -1 -1000 -1000 -1000 -10\n"
    large = "DontCare -1 -1 -10 0 0 100 100 -1 -1 -1 -1000 -1000 -1000 -10\n"
    cases = [
        ("priority_and_duplicate", car + small, [[10, 10, 40, 40]] * 2, [0.9, 0.8], (1, 1, 0, 0)),
        ("covered_by_large_dontcare", large, [[10, 10, 30, 30]], [0.9], (0, 1, 0, 0)),
        ("matching_dontcare", small, [[10, 10, 40, 40]] * 2, [0.9, 0.8], (0, 0, 0, 2)),
        ("empty_annotation", "", [[10, 10, 30, 30]], [0.8], (0, 1, 0, 0)),
        ("no_detections", car, [], [], (0, 0, 1, 0)),
    ]
    rows = []
    for name, source, boxes, scores, expected in cases:
        path = annotations / f"{name}.txt"
        path.write_text(source, encoding="utf-8")
        result = evaluate_frame(read_labels(path), boxes, scores)
        assert tuple(result[key] for key in ("TP", "FP", "FN", "ignored_predictions")) == expected
        rows.append({"case": name, "boxes": boxes, "scores": scores, "result": result})
    iou = float(box_iou((10, 10, 30, 30), np.array([[0, 0, 100, 100]]))[0])
    assert np.isclose(iou, 0.04)
    write_json(output / "examples/matching.json", {"cases": rows, "large_dontcare_iou": iou,
                                                    "large_dontcare_prediction_coverage": 1.0})


def blur_examples(output: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Rectangle

    def car(index, box, depth):
        return KittiObject(index, "Car", 0, 0, box, depth)

    class Direction:
        def choice(self, _):
            return self.value

    random = Direction()
    cases = [
        ("Rightward", [car(0, (12, 12, 27, 37), 10)], 1),
        ("Leftward", [car(0, (28, 12, 43, 37), 10)], -1),
        ("Clipped at right edge", [car(0, (53, 12, 66, 37), 10)], 1),
        ("Far trail behind sharp near car",
         [car(0, (16, 12, 26, 37), 20), car(1, (31, 12, 43, 37), 10)], 1),
    ]
    figure, axes = plt.subplots(2, 4, figsize=(11, 4.7), layout="constrained")
    results = []
    for column, (name, objects, direction) in enumerate(cases):
        image = np.zeros((48, 68, 3), dtype=np.uint8)
        image[:] = (39, 48, 55)
        boxes = [obj.bbox for obj in objects]
        for (x1, y1, x2, y2), color in zip(boxes, [(220, 105, 69), (52, 182, 124)]):
            image[y1:y2, x1:x2] = color
        speeds = {index: (0 if index else 108) for index in range(len(objects))}
        random.value = direction
        blurred = local_motion_blur(image, objects, 400, speeds, 20, random)
        lengths = [blur_length(400, speeds[obj.index], 20, obj.depth) for obj in objects]
        x1, y1, x2, y2 = boxes[0]
        left = max(0, x1 - (lengths[0] - 1 if direction < 0 else 0))
        right = min(image.shape[1], x2 + (lengths[0] - 1 if direction > 0 else 0))
        allowed = np.zeros(image.shape[:2], dtype=bool)
        allowed[y1:y2, left:right] = True
        assert np.array_equal(image[~allowed], blurred[~allowed])
        assert np.any(blurred[y1:y2, x2:right] != image[y1:y2, x2:right]) if direction > 0 else np.any(
            blurred[y1:y2, left:x1] != image[y1:y2, left:x1])
        if len(objects) == 2:
            x1, y1, x2, y2 = boxes[1]
            assert np.array_equal(image[y1:y2, x1:x2], blurred[y1:y2, x1:x2])
        assert [obj.bbox for obj in objects] == boxes
        sharp = evaluate_frame(objects, boxes, [0.9] * len(boxes))
        assert sharp["TP"] == len(objects)
        for row, pixels in enumerate((image, blurred)):
            axes[row, column].imshow(pixels)
            for x1, y1, x2, y2 in boxes:
                axes[row, column].add_patch(Rectangle((x1-.5, y1-.5), x2-x1, y2-y1,
                                                      edgecolor="#f5e64e", fill=False, linewidth=1))
            axes[row, column].set_axis_off()
        axes[0, column].set_title(name, fontsize=9)
        results.append({"case": name, "direction": direction, "lengths_px": lengths,
                        "frame_width": image.shape[1], "support_x_half_open": [left, right],
                        "original_and_evaluation_boxes": boxes, "TP_for_original_boxes": sharp["TP"]})
    figure.suptitle("Synthetic blur checks: original (top), blurred (bottom). Yellow = fixed reference box")
    path = output / "examples/blur_geometry.png"
    path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(path, dpi=160)
    plt.close(figure)
    write_json(path.with_suffix(".json"), results)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=Path("validation/technical/input"))
    parser.add_argument("--saved", type=Path, default=Path("validation/technical/saved"))
    parser.add_argument("--output", type=Path, default=Path("artifacts/bundle_verification"))
    args = parser.parse_args()
    write_json(args.output / "replay.json", replay(args.input, args.saved))
    write_json(args.output / "p2.json", check_p2(args.input, args.saved, args.output))
    metric_examples(args.output)
    blur_examples(args.output)
    test_ids = (args.saved / "prepared/splits/test.txt").read_text().split()
    groups = {key: f"synthetic_{index // 2}" for index, key in enumerate(test_ids)}
    write_json(args.output / "synthetic_groups.json", groups)
    result = analyze_experiment(args.saved / "evaluations", args.output / "analysis",
                                expected_seeds=(0,), allow_synthetic=True, frame_groups=groups)
    generate_report(result, args.output / "analysis")
    print("Saved detection replay, original boxes, P2 training pool and synthetic group analysis passed")


if __name__ == "__main__":
    main()
