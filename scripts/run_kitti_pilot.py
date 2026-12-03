"""Короткая проверка YOLOv8s и P3 на реальных кадрах KITTI."""

import argparse
import gc
import importlib.metadata
import json
import math
import os
import platform
import shutil
import time
from pathlib import Path
from zipfile import ZipFile

from check_pretrained import COCO_SHA, GOPRO_SHA, P3_SOURCE_SHA, verify_hash
from motion_blur import pipeline
from motion_blur.config import DEFAULT_CONFIG, PROJECT_ROOT, load_config, protocol_hash, write_json
from motion_blur.data import read_ids
from motion_blur.runtime import resolve_device, synchronize
from motion_blur.sequences import read_raw_frames


PILOT_SPLIT = PROJECT_ROOT / "splits/kitti_pilot.json"
CONDITIONS = ["clean", "v90_t20"]


def read_selection() -> dict:
    selection = json.loads(PILOT_SPLIT.read_text(encoding="utf-8"))
    train_pool, test = map(set, (selection["train_pool"], selection["test"]))
    if (len(selection["train_pool"]) != 54 or len(train_pool) != 54
            or len(selection["test"]) != 6 or len(test) != 6):
        raise ValueError("Для пилота нужны 54 исходных обучающих и 6 контрольных кадров")
    approved_pool = set(read_ids(PROJECT_ROOT / "splits/chen_train.txt"))
    raw = read_raw_frames()
    if not (train_pool | test) <= approved_pool or {raw[k][0] for k in train_pool} & {raw[k][0] for k in test}:
        raise ValueError("Пилот должен использовать отдельные поездки из исходной обучающей части")
    return selection


def extract_subset(archives: list[Path], destination: Path, selection: dict) -> None:
    for folder, suffix, path in zip(("image_2", "label_2", "calib"), ("png", "txt", "txt"), archives, strict=True):
        target = destination / "training" / folder
        target.mkdir(parents=True, exist_ok=True)
        with ZipFile(path) as archive:
            for frame in sorted(selection["train_pool"] + selection["test"]):
                name = f"{frame}.{suffix}"
                (target / name).write_bytes(archive.read(f"training/{folder}/{name}"))


class Memory:
    """Пиковые значения CUDA или замеры MPS в контрольных точках."""

    def __init__(self, device: str) -> None:
        import torch

        self.device = device
        self.torch = torch
        self.samples = []
        if device == "mps":
            torch.mps.empty_cache()
        elif device.startswith("cuda:"):
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats(device)
        self.sample()

    def sample(self) -> None:
        synchronize(self.device)
        if self.device == "mps":
            self.samples.append((self.torch.mps.current_allocated_memory(), self.torch.mps.driver_allocated_memory()))

    def result(self) -> dict:
        if self.device == "mps":
            return {"kind": "mps_sampled", "samples": len(self.samples),
                    "max_sampled_tensor_bytes": max(x for x, _ in self.samples),
                    "max_sampled_driver_bytes": max(x for _, x in self.samples)}
        if self.device.startswith("cuda:"):
            return {"kind": "cuda_peak",
                    "peak_allocated_bytes": self.torch.cuda.max_memory_allocated(self.device),
                    "peak_reserved_bytes": self.torch.cuda.max_memory_reserved(self.device)}
        return {"kind": "cpu"}


def run(args: argparse.Namespace) -> None:
    config = load_config(args.config)
    if config["experiment"]["status"] != "research":
        raise ValueError("В качестве исходного конфига нужен исследовательский протокол")
    original_hash = protocol_hash(config)
    device = resolve_device(args.device)
    if device == "cpu" and not args.allow_cpu:
        raise ValueError("Для ресурсного пилота нужен GPU. --allow-cpu включает только проверку пути запуска")
    import torch

    selection = read_selection()
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=False)
    source = args.kitti.resolve() if args.kitti else output / "kitti"
    if args.archives:
        extract_subset(args.archives, source, selection)
    split_paths = {}
    for part in ("train_pool", "test"):
        path = output / f"{part}.txt"
        path.write_text("\n".join(selection[part]) + "\n", encoding="utf-8")
        split_paths[part] = str(path)
    config["dataset"].update(root=str(source), prepared=str(output / "prepared"),
                             train_ids=split_paths["train_pool"], test_ids=split_paths["test"],
                             validation_fraction=6 / 54, strict_counts=False)
    config["experiment"].update(output=str(output / "run"), status="resource_pilot", seeds=[0])
    config["training"].update(epochs=1, device=device, model=str(args.coco.resolve()))
    config["evaluation"]["device"] = device
    config["deblurring"].update(repository=str(args.repository.resolve()), weights=str(args.gopro.resolve()))
    if config["training"]["imgsz"] != 640 or config["training"]["batch"] != 16 or config["training"]["amp"]:
        raise ValueError("Для прогона требуются вход 640, батч 16 и AMP=False из основного протокола")
    summary_path = output / "pilot_report.json"
    versions = pipeline.environment()
    versions["packages"].update({pkg: importlib.metadata.version(pkg) for pkg in ("pretrainedmodels", "pillow")})
    summary = {
        "status": "running", "scientific_result": False, "research_protocol_hash": original_hash,
        "pilot_protocol_hash": protocol_hash(config), "device": device,
        "hardware": args.hardware or (torch.cuda.get_device_name(device) if device.startswith("cuda:") else platform.machine()),
        "system_ram_bytes": args.system_ram_bytes,
        "gpu_total_bytes": torch.cuda.get_device_properties(device).total_memory if device.startswith("cuda:") else None,
        "mps_recommended_max_bytes": torch.mps.recommended_max_memory() if device == "mps" else None,
        "mps_cpu_fallback": os.environ.get("PYTORCH_ENABLE_MPS_FALLBACK", "0") == "1",
        "torch_cuda_version": torch.version.cuda, "environment": versions,
        "imgsz": 640, "batch": 16, "amp": False, "epochs": 1, "seed": 0, "conditions": CONDITIONS,
        "training": [], "evaluation": [],
    }
    write_json(summary_path, summary)
    stage = "verify_weights"
    try:
        summary["weights"] = {
            "yolov8s_sha256": verify_hash(args.coco, COCO_SHA),
            "fpn_inception_sha256": verify_hash(args.gopro, GOPRO_SHA),
            "fpn_source_sha256": verify_hash(args.repository / "models/fpn_inception.py", P3_SOURCE_SHA),
        }
        stage = "prepare"
        disk = shutil.disk_usage(output)
        manifest = pipeline.prepare(config)
        if manifest["counts"] != {"source_train": 54, "train": 48, "val": 6, "test": 6}:
            raise ValueError("Разбиение не даёт три полных батча по 16")
        summary["frames"] = manifest["ids"]
        summary["dataset_sha256"] = manifest["dataset_sha256"]
        stage = "corrupt"
        caches = pipeline.generate_conditions(config, CONDITIONS)
        summary["disk"] = {
            "free_before_prepare_bytes": disk.free,
            "free_after_cache_bytes": shutil.disk_usage(output).free,
            "conditions": {p.name: {"image_bytes": sum(x.stat().st_size for x in p.glob("*.png")),
                                    "copied_or_generated_bytes": sum(x.stat().st_size for x in p.glob("*.png") if not x.is_symlink())}
                           for p in caches},
        }
        write_json(summary_path, summary)
        for method in ("B0", "P1", "P2"):
            stage = f"train_{method}"
            memory = Memory(device)
            batches = []

            def batch_end(trainer):
                loss = float(trainer.loss.detach().cpu())
                if not math.isfinite(loss):
                    raise ValueError("На обучающем батче получен неконечный loss")
                batches.append({"batch_size": trainer.train_loader.batch_size, "loss": loss})
                memory.sample()

            started = time.monotonic()
            [checkpoint] = pipeline.train(config, [method], [0], batch_callback=batch_end)
            if len(batches) != 3 or any(batch["batch_size"] != 16 for batch in batches):
                raise ValueError("Ожидались три полных батча по 16 кадров")
            summary["training"].append({"method": method, "batches": batches,
                                        "checkpoint_sha256": pipeline.file_hash(checkpoint),
                                        "seconds": time.monotonic() - started, "memory": memory.result()})
            write_json(summary_path, summary)
            gc.collect()
        for method in ("B0", "P1", "P2", "P3"):
            stage = f"evaluate_{method}"
            memory = Memory(device)
            started = time.monotonic()
            results = pipeline.evaluate(config, [method], [0], CONDITIONS, frame_callback=memory.sample)
            if len(results) != 4:
                raise ValueError("Нужны два условия и два порога IoU для каждого метода")
            for path in results:
                data = json.loads(path.read_text(encoding="utf-8"))
                if data["summary"]["frames"] != 6:
                    raise ValueError("Оценка должна охватывать все шесть контрольных кадров")
            summary["evaluation"].append({"method": method, "metric_files": [p.relative_to(output).as_posix() for p in results],
                                          "detector_sha256": data["weights_sha256"],
                                          "seconds": time.monotonic() - started, "memory": memory.result()})
            write_json(summary_path, summary)
            gc.collect()
        summary["status"] = "passed_gpu" if device != "cpu" else "passed_cpu_only"
    except BaseException as error:
        summary.update(status="failed", stage=stage, error=f"{type(error).__name__}: {error}")
        raise
    finally:
        write_json(summary_path, summary)
    print(summary_path)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--kitti", type=Path, help="Каталог с полным KITTI или выбранными кадрами")
    source.add_argument("--archives", type=Path, nargs=3, metavar=("IMAGES", "LABELS", "CALIB"),
                        help="Извлечь выбранные кадры из трёх официальных ZIP")
    parser.add_argument("--output", type=Path, default=Path("artifacts/kitti_pilot"))
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--hardware", help="Модель устройства, если среда не сообщает её автоматически")
    parser.add_argument("--system-ram-bytes", type=int, help="Объём оперативной памяти в байтах")
    parser.add_argument("--allow-cpu", action="store_true", help="Разрешить диагностику без GPU")
    parser.add_argument("--coco", type=Path, default=Path("yolov8s.pt"))
    parser.add_argument("--gopro", type=Path, default=Path("weights/fpn_inception.h5"))
    parser.add_argument("--repository", type=Path, default=Path("external/DeblurGANv2"))
    run(parser.parse_args())


if __name__ == "__main__":
    main()
