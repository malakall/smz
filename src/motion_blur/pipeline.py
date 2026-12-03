"""Сценарии подготовки, обучения, оценки и анализа."""

from __future__ import annotations

import hashlib
import importlib.metadata
import json
import platform
import shutil
from pathlib import Path
from typing import Any, Callable

import numpy as np

from .config import condition_name, conditions, protocol_hash, write_json


def file_hash(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def environment() -> dict:
    versions = {}
    for name in ("numpy", "opencv-python", "scipy", "ultralytics", "torch", "torchvision"):
        try:
            versions[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            versions[name] = None
    return {"python": platform.python_version(), "platform": platform.platform(), "packages": versions}


def paths(config: dict) -> tuple[Path, Path]:
    return Path(config["dataset"]["prepared"]), Path(config["experiment"]["output"])


def prepared_manifest(config: dict) -> dict:
    from .data import read_ids, resolve_training_root, validate_sources

    prepared, _ = paths(config)
    path = prepared / "manifest.json"
    if not path.exists():
        raise FileNotFoundError("First run: motion-blur prepare")
    manifest = json.loads(path.read_text(encoding="utf-8"))
    dataset = config["dataset"]
    if Path(manifest["source_root"]) != resolve_training_root(dataset["root"]):
        raise ValueError("Prepared dataset points to another KITTI source root; rerun prepare")
    if (manifest["seed"] != dataset["split_seed"]
            or manifest["val_fraction"] != dataset["validation_fraction"]):
        raise ValueError("Prepared validation split differs from the current protocol")
    if not manifest.get("prepared_files") or not manifest.get("prepared_images") or not manifest.get("length_pool_sha256"):
        raise ValueError("Prepared dataset lacks derived-file checksums; rerun prepare")
    if Path(manifest["prepared_root"]) != prepared.resolve():
        raise ValueError("Prepared dataset moved; rerun prepare to regenerate its absolute paths")
    for name, config_key in (("train", "train_ids"), ("test", "test_ids")):
        if file_hash(Path(dataset[config_key])) != manifest["source_split_sha256"][name]:
            raise ValueError("Prepared frame lists differ from the current configuration")
    original_train = set(read_ids(dataset["train_ids"]))
    test = set(read_ids(dataset["test_ids"]))
    ids = manifest["ids"]
    if (set(ids["train"]) | set(ids["val"]) != original_train
            or set(ids["train"]) & set(ids["val"])
            or set(ids["test"]) != test or original_train & test):
        raise ValueError("Prepared train/validation/test membership is inconsistent")
    if dataset["strict_counts"] and (
        not manifest.get("protocol_counts_verified")
        or len(original_train) != 3712 or len(test) != 3769
    ):
        raise ValueError("Research runs require the full verified 3712/3769 split")
    validate_sources(manifest)
    for suffix, expected in manifest["length_pool_sha256"].items():
        if file_hash(prepared / f"length_pool.{suffix}") != expected:
            raise ValueError("P2 length pool changed after preparation; rerun prepare")
    return manifest


def prepare(config: dict) -> dict:
    from .blur import build_length_pool
    from .data import prepare_dataset
    from .sequences import RAW_FRAME_MAP, audit_splits, read_raw_frames

    dataset = config["dataset"]
    prepared, output = paths(config)
    manifest = prepare_dataset(
        Path(dataset["root"]), Path(dataset["train_ids"]), Path(dataset["test_ids"]), prepared,
        val_fraction=dataset["validation_fraction"], seed=dataset["split_seed"],
        expected_counts=dataset["strict_counts"],
    )
    if config["experiment"]["status"] == "research":
        manifest["raw_frame_map_sha256"] = file_hash(RAW_FRAME_MAP)
        write_json(output / "split_audit.json", audit_splits(manifest["ids"], read_raw_frames()))
    build_length_pool(
        Path(dataset["root"]), manifest["ids"]["train"], prepared / "length_pool.npy",
        seed=dataset["split_seed"], samples_per_object=config["experiment"]["length_pool_samples"],
    )
    manifest["length_pool_sha256"] = {
        suffix: file_hash(prepared / f"length_pool.{suffix}") for suffix in ("npy", "json")
    }
    write_json(prepared / "manifest.json", manifest)
    write_json(output / "protocol.json", {
        "protocol_hash": protocol_hash(config), "config": config, "environment": environment(),
        "dataset_sha256": manifest["dataset_sha256"], "status": config["experiment"]["status"],
    })
    return manifest


def selected_conditions(config: dict, names: list[str] | None) -> list[tuple[int, int]]:
    values = conditions(config)
    if names is None:
        return values
    selected = [v for v in values if condition_name(*v) in names]
    unknown = set(names) - {condition_name(*v) for v in selected}
    if unknown:
        raise ValueError(f"Unknown conditions: {sorted(unknown)}")
    return selected


def validate_selection(config: dict, methods: list[str], seeds: list[int], *, training: bool = False) -> None:
    """Проверяет выбор методов и seed до загрузки моделей."""
    allowed_methods = {"B0", "P1", "P2"} if training else {"B0", "P1", "P2", "P3"}
    if not methods or len(methods) != len(set(methods)) or not set(methods) <= allowed_methods:
        raise ValueError(f"Select unique methods from {sorted(allowed_methods)}")
    if (not seeds or any(type(seed) is not int or seed < 0 for seed in seeds)
            or len(seeds) != len(set(seeds))):
        raise ValueError("Select unique non-negative integer seeds")
    if config["experiment"]["status"] == "research" and not set(seeds) <= {0, 1, 2}:
        raise ValueError("Research seeds must be a subset of 0, 1, 2")


def validate_condition(
    config: dict,
    manifest: dict,
    speed: int,
    exposure: int,
    *,
    verify_images: bool = True,
) -> dict:
    """Проверяет параметры, состав и целостность тестовой выборки."""
    if (speed, exposure) not in conditions(config):
        raise ValueError("Condition is outside the configured experiment grid")
    _, output = paths(config)
    directory = output / "conditions" / condition_name(speed, exposure)
    cache = json.loads((directory / "manifest.json").read_text(encoding="utf-8"))
    signature = {
        "protocol_hash": protocol_hash(config), "dataset_sha256": manifest["dataset_sha256"],
        "speed_kmh": speed, "exposure_ms": exposure,
        "corruption_seed": config["experiment"]["corruption_seed"],
        "status": config["experiment"]["status"],
    }
    if not isinstance(cache, dict) or any(cache.get(key) != value for key, value in signature.items()):
        raise ValueError(f"Stale condition cache: {directory}; use a separate output directory")
    expected_ids = manifest["ids"]["test"]
    hashes = cache.get("image_sha256")
    if (cache.get("frame_ids") != expected_ids or not isinstance(hashes, dict)
            or set(hashes) != set(expected_ids)):
        raise ValueError(f"Condition cache has missing or extra frames: {directory}")
    if verify_images and not all(
        (directory / f"{key}.png").is_file() and file_hash(directory / f"{key}.png") == checksum
        for key, checksum in hashes.items()
    ):
        raise ValueError(f"Incomplete or modified condition cache: {directory}")
    return cache


def generate_conditions(config: dict, names: list[str] | None = None) -> list[Path]:
    from .blur import local_motion_blur
    from .data import attach_image, frame_seed, image_path, load_image, read_focal, read_labels, save_image

    manifest = prepared_manifest(config)
    _, output = paths(config)
    root = Path(manifest["source_root"])
    done = []
    for speed, exposure in selected_conditions(config, names):
        name = condition_name(speed, exposure)
        directory = output / "conditions" / name
        marker = directory / "manifest.json"
        signature = {
            "protocol_hash": protocol_hash(config), "dataset_sha256": manifest["dataset_sha256"],
            "speed_kmh": speed, "exposure_ms": exposure,
            "corruption_seed": config["experiment"]["corruption_seed"],
            "status": config["experiment"]["status"],
        }
        if marker.exists():
            validate_condition(config, manifest, speed, exposure)
            done.append(directory)
            continue
        directory.mkdir(parents=True, exist_ok=True)
        ids = manifest["ids"]["test"]
        source_size = sum(image_path(root, key).stat().st_size for key in ids) if speed else 0
        if speed and shutil.disk_usage(directory).free < source_size * 1.5:
            raise OSError(f"Insufficient disk space to cache {name}; use a disk with more free space")
        hashes = {}
        for index, key in enumerate(ids):
            source = image_path(root, key)
            destination = directory / f"{key}.png"
            if speed == 0:
                attach_image(source, destination)
            else:
                image = load_image(source)
                objects = read_labels(root / "label_2" / f"{key}.txt")
                rng = np.random.default_rng(frame_seed(config["experiment"]["corruption_seed"], key))
                transformed = local_motion_blur(
                    image, objects, read_focal(root / "calib" / f"{key}.txt"), speed, exposure, rng,
                )
                save_image(destination, transformed)
            hashes[key] = file_hash(destination)
            if (index + 1) % 100 == 0:
                print(f"{name}: {index + 1}/{len(ids)}", flush=True)
        write_json(marker, {**signature, "frame_ids": ids, "image_sha256": hashes})
        done.append(directory)
    return done


def train(
    config: dict, methods: list[str], seeds: list[int], *,
    batch_callback: Callable[[Any], None] | None = None,
) -> list[Path]:
    validate_selection(config, methods, seeds, training=True)
    from .runtime import experiment_device
    from .training import train_model

    prepared, output = paths(config)
    manifest = prepared_manifest(config)
    options = dict(config["training"])
    options["device"] = experiment_device(config)
    result = []
    for method in methods:
        if method not in {"B0", "P1", "P2"}:
            raise ValueError("Only B0, P1, P2 are trained; P3 reuses B0")
        for seed in seeds:
            directory = output / "training" / method / f"seed{seed}"
            completed = directory / "completed.json"
            if completed.exists():
                previous = json.loads(completed.read_text(encoding="utf-8"))
                if previous["protocol_hash"] != protocol_hash(config):
                    raise ValueError(f"Protocol changed for existing training run: {directory}")
                if previous["dataset_sha256"] != manifest["dataset_sha256"]:
                    raise ValueError("Dataset changed for existing training run")
                best = Path(previous["best"])
                if best.exists() and file_hash(best) == previous["weights_sha256"]:
                    result.append(best)
                    continue
                raise ValueError(f"Missing or modified weights: {best}")
            best = train_model(
                prepared, Path(config["dataset"]["root"]), directory, method, seed,
                prepared / "length_pool.npy", train_options=options, batch_callback=batch_callback,
            )
            write_json(completed, {
                "best": str(best.resolve()), "weights_sha256": file_hash(best),
                "method": method, "seed": seed, "protocol_hash": protocol_hash(config),
                "dataset_sha256": manifest["dataset_sha256"], "status": config["experiment"]["status"],
            })
            result.append(best)
    return result


def baseline_spread(config: dict) -> dict:
    """Сохраняет разброс Recall и AP50 по запускам B0."""
    manifest = prepared_manifest(config)
    _, output = paths(config)
    summaries = []
    for name in ("clean", "v90_t20"):
        per_seed = []
        for seed in config["experiment"]["seeds"]:
            path = output / "evaluations" / "B0" / f"seed{seed}" / name / "metrics_iou0.5.json"
            if not path.is_file():
                raise FileNotFoundError(f"Evaluate B0 before measuring its spread: {path}")
            record = json.loads(path.read_text(encoding="utf-8"))
            if (record["protocol_hash"] != protocol_hash(config)
                    or record["test_manifest_hash"] != manifest["dataset_sha256"]):
                raise ValueError("Baseline evaluation belongs to another protocol or test set")
            if [row["frame_id"] for row in record["frames"]] != manifest["ids"]["test"]:
                raise ValueError("Baseline spread requires the complete prepared test set")
            per_seed.append({"seed": seed, "recall": record["summary"]["recall"],
                             "AP50": record["summary"]["AP50"]})
        metrics = {}
        for metric in ("recall", "AP50"):
            values = [row[metric] for row in per_seed if row[metric] is not None]
            metrics[metric] = {"mean": float(np.mean(values)) if values else None,
                               "std": float(np.std(values, ddof=1)) if len(values) > 1 else None}
        summaries.append({"condition": name, "per_seed": per_seed, "metrics": metrics})
    result = {
        "status": config["experiment"]["status"], "stage": "before_P1_P2_training",
        "protocol_hash": protocol_hash(config), "test_manifest_hash": manifest["dataset_sha256"],
        "prior_assumed_std": 0.01, "conditions": summaries,
        "thresholds_changed": False,
        "note": "Observed baseline spread; H1/H2/H3 thresholds remain fixed regardless of this estimate.",
    }
    write_json(output / "baseline_spread.json", result)
    return result


def checkpoint(config: dict, method: str, seed: int) -> Path:
    validate_selection(config, [method], [seed])
    _, output = paths(config)
    trained_method = "B0" if method == "P3" else method
    marker = output / "training" / trained_method / f"seed{seed}" / "completed.json"
    if not marker.exists():
        raise FileNotFoundError(f"Train {trained_method}, seed {seed} first")
    entry = json.loads(marker.read_text(encoding="utf-8"))
    if entry["protocol_hash"] != protocol_hash(config):
        raise ValueError("Checkpoint belongs to another protocol")
    if entry["dataset_sha256"] != prepared_manifest(config)["dataset_sha256"]:
        raise ValueError("Checkpoint belongs to another dataset")
    path = Path(entry["best"])
    if file_hash(path) != entry["weights_sha256"]:
        raise ValueError(f"Weights checksum mismatch: {path}")
    return path


def evaluate(
    config: dict, methods: list[str], seeds: list[int], names: list[str] | None = None, *,
    frame_callback: Callable[[], None] | None = None,
) -> list[Path]:
    validate_selection(config, methods, seeds)
    from .data import load_image, read_labels
    from .inference import Deblurrer, Detector
    from .runtime import experiment_device
    from .metrics import evaluate_frame, summarize_frames

    manifest = prepared_manifest(config)
    _, output = paths(config)
    root = Path(manifest["source_root"])
    evaluation = config["evaluation"]
    device = experiment_device(config)
    written = []
    for method in methods:
        deblurrer = None
        if method == "P3":
            deblurrer = Deblurrer(
                Path(config["deblurring"]["repository"]), Path(config["deblurring"]["weights"]),
                device=device,
            )
        for seed in seeds:
            weights = checkpoint(config, method, seed)
            detector = Detector(
                weights, device=device, image_size=config["training"]["imgsz"],
                confidence=evaluation["ap_confidence"], nms_iou=evaluation["nms_iou"],
            )
            for speed, exposure in selected_conditions(config, names):
                name = condition_name(speed, exposure)
                condition_dir = output / "conditions" / name
                condition_manifest = validate_condition(config, manifest, speed, exposure, verify_images=False)
                rows = {iou: [] for iou in evaluation["iou_thresholds"]}
                predictions = []
                for index, key in enumerate(manifest["ids"]["test"]):
                    path = condition_dir / f"{key}.png"
                    if file_hash(path) != condition_manifest["image_sha256"][key]:
                        raise ValueError(f"Modified test image: {path}")
                    image = load_image(path)
                    if deblurrer is not None:
                        image = deblurrer(image)
                    boxes, scores = detector.predict(image)
                    objects = read_labels(root / "label_2" / f"{key}.txt")
                    predictions.append({"frame_id": key, "boxes": boxes.tolist(), "scores": scores.tolist()})
                    for iou in rows:
                        high = evaluate_frame(objects, boxes, scores, iou_threshold=iou,
                                              confidence_threshold=evaluation["confidence"])
                        low = evaluate_frame(objects, boxes, scores, iou_threshold=iou,
                                             confidence_threshold=evaluation["ap_confidence"])
                        high["frame_id"] = key
                        high["ap_ranked"] = low["ranked"]
                        rows[iou].append(high)
                    if frame_callback is not None:
                        frame_callback()
                    if (index + 1) % 100 == 0:
                        print(f"{method}/{seed}/{name}: {index + 1}/{len(predictions)}", flush=True)
                metadata = {
                    "method": method, "seed": seed, "speed_kmh": speed, "exposure_ms": exposure,
                    "protocol_hash": protocol_hash(config), "test_manifest_hash": manifest["dataset_sha256"],
                    "status": config["experiment"]["status"], "weights_sha256": file_hash(weights),
                    "environment": environment(),
                }
                if method == "P3":
                    metadata["deblur_weights_sha256"] = file_hash(Path(config["deblurring"]["weights"]))
                    metadata["deblurring"] = deblurrer.metadata
                target = output / "evaluations" / method / f"seed{seed}" / name
                write_json(target / "predictions.json", {**metadata, "predictions": predictions})
                for iou, frame_results in rows.items():
                    destination = target / f"metrics_iou{iou:g}.json"
                    summary = summarize_frames(frame_results)
                    metric_name = f"AP{round(iou * 100)}"
                    if metric_name != "AP50":
                        summary[metric_name] = summary.pop("AP50")
                    write_json(destination, {**metadata, "iou_threshold": iou, "frames": frame_results,
                                             "ap_metric": metric_name, "summary": summary})
                    written.append(destination)
    return written


def benchmark(config: dict, method: str, seed: int, name: str = "clean") -> dict:
    validate_selection(config, [method], [seed])
    from .data import load_image
    from .inference import Deblurrer, Detector, benchmark_pipeline
    from .runtime import experiment_device

    manifest = prepared_manifest(config)
    _, output = paths(config)
    image_dir = output / "conditions" / name
    [(speed, exposure)] = selected_conditions(config, [name])
    validate_condition(config, manifest, speed, exposure)
    device = experiment_device(config)
    if config["experiment"]["status"] == "research" and device == "cpu":
        raise ValueError("Research latency requires one available GPU; CPU timing is technical validation only")
    detector = Detector(checkpoint(config, method, seed), device=device,
                        image_size=config["training"]["imgsz"], confidence=0.001, nms_iou=0.7)
    deblur = Deblurrer(Path(config["deblurring"]["repository"]), Path(config["deblurring"]["weights"]),
                       device=device) if method == "P3" else None
    def images():
        for key in manifest["ids"]["test"]:
            yield load_image(image_dir / f"{key}.png")

    timing = benchmark_pipeline(
        detector, images, deblur, warmup=config["benchmark"]["warmup"], repeats=config["benchmark"]["repeats"],
    )
    result = {
        "method": method, "seed": seed, "condition": name, **timing,
        "environment": environment(), "status": config["experiment"]["status"],
        "protocol_hash": protocol_hash(config),
        "test_manifest_hash": manifest["dataset_sha256"],
    }
    if deblur is not None:
        result["deblurring"] = deblur.metadata
    write_json(output / "latency" / f"{method}_seed{seed}_{name}.json", result)
    return result


def doctor(config: dict) -> dict:
    from .runtime import experiment_device

    result = environment()
    missing = []
    dataset = config["dataset"]
    for field in ("root", "train_ids", "test_ids"):
        if not Path(dataset[field]).exists():
            missing.append(str(dataset[field]))
    for field in ("repository", "weights"):
        if not Path(config["deblurring"][field]).exists():
            missing.append(str(config["deblurring"][field]))
    try:
        result["resolved_device"] = experiment_device(config)
        result["accelerator_available"] = result["resolved_device"] != "cpu"
        result["device_error"] = None
    except (ImportError, ValueError) as exc:
        result["resolved_device"] = None
        result["accelerator_available"] = False
        result["device_error"] = str(exc)
    result["missing_inputs"] = missing
    result["full_experiment_ready"] = not missing and result["accelerator_available"]
    result["message"] = ("Для основного опыта нужны реальные KITTI, веса YOLOv8s COCO и DeblurGAN-v2. "
                         "Для согласованного замера задержки нужен один доступный GPU любого "
                         "совместимого производителя; CPU доступен для отдельных этапов и технических проверок.")
    return result


def analyze(config: dict) -> dict:
    from .report import generate_report
    from .sequences import RAW_FRAME_MAP, read_raw_frames
    from .statistics import analyze_experiment

    _, output = paths(config)
    manifest = prepared_manifest(config)
    frame_groups = None
    if config["experiment"]["status"] == "research":
        if manifest.get("raw_frame_map_sha256") != file_hash(RAW_FRAME_MAP):
            raise ValueError("Raw drive mapping changed since preparation")
        raw = read_raw_frames()
        frame_groups = {key: raw[key][0] for key in manifest["ids"]["test"]}
    result = analyze_experiment(
        output / "evaluations", output / "analysis",
        bootstrap_replicates=config["evaluation"]["bootstrap_replicates"],
        seed=config["evaluation"]["bootstrap_seed"],
        expected_frame_ids=manifest["ids"]["test"],
        expected_protocol_hash=protocol_hash(config),
        expected_test_manifest_hash=manifest["dataset_sha256"],
        frame_groups=frame_groups,
    )
    report = generate_report(result, output / "analysis")
    return {"report": str(report), "status": result.get("status", result.get("complete"))}


def run_experiment(config: dict) -> dict:
    check = doctor(config)
    if not check["full_experiment_ready"]:
        raise ValueError(f"Full run preflight failed: {json.dumps(check, ensure_ascii=False)}")
    if check.get("resolved_device"):
        from copy import deepcopy

        config = deepcopy(config)
        config["training"]["device"] = config["evaluation"]["device"] = check["resolved_device"]
    prepare(config)
    generate_conditions(config)
    seeds = config["experiment"]["seeds"]
    train(config, ["B0"], seeds)
    evaluate(config, ["B0"], seeds)
    baseline_spread(config)
    train(config, ["P1", "P2"], seeds)
    evaluate(config, ["P1", "P2", "P3"], seeds)
    for method in ("B0", "P1", "P2", "P3"):
        for seed in seeds:
            benchmark(config, method, seed)
    return analyze(config)
