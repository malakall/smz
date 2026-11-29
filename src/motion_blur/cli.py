"""Команды для запуска этапов эксперимента."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from . import pipeline
from .config import DEFAULT_CONFIG, load_config


def parser() -> argparse.ArgumentParser:
    root = argparse.ArgumentParser(description="Эксперимент с размытием транспортных средств")
    root.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    commands = root.add_subparsers(dest="command", required=True)
    commands.add_parser("doctor", help="Проверить среду и входные файлы")
    commands.add_parser("prepare", help="Подготовить KITTI, метки YOLO и пул P2")
    corrupt = commands.add_parser("corrupt", help="Создать общие тестовые условия")
    corrupt.add_argument("--conditions", nargs="+")
    for name in ("train", "evaluate"):
        stage = commands.add_parser(name)
        stage.add_argument("--methods", nargs="+", choices=["B0", "P1", "P2", "P3"],
                           default=["B0", "P1", "P2"] if name == "train" else ["B0", "P1", "P2", "P3"])
        stage.add_argument("--seeds", nargs="+", type=int)
        if name == "evaluate":
            stage.add_argument("--conditions", nargs="+")
    timing = commands.add_parser("benchmark")
    timing.add_argument("--method", choices=["B0", "P1", "P2", "P3"], required=True)
    timing.add_argument("--seed", type=int, default=0)
    timing.add_argument("--condition", default="clean")
    commands.add_parser("analyze", help="Посчитать статистику и сохранить отчёт")
    commands.add_parser("baseline-summary", help="Сохранить разброс B0 до обучения P1 и P2")
    smoke = commands.add_parser("smoke", help="Проверить цепочку на искусственных данных")
    smoke.add_argument("--output", type=Path, default=Path("artifacts/smoke"))
    smoke.add_argument("--train", action="store_true", help="Обучить B0, P1 и P2 по одной эпохе на CPU")
    smoke.add_argument("--input", type=Path, help="Использовать приложенные искусственные кадры")
    commands.add_parser("run", help="Запустить весь протокол на KITTI")
    return root


def main(argv: list[str] | None = None) -> None:
    args = parser().parse_args(argv)
    try:
        config = load_config(args.config)
        if args.command == "doctor":
            result = pipeline.doctor(config)
        elif args.command == "prepare":
            manifest = pipeline.prepare(config)
            result = {key: manifest[key] for key in ("counts", "dataset_sha256", "data_yaml")}
            result["manifest"] = str(Path(config["dataset"]["prepared"]) / "manifest.json")
        elif args.command == "corrupt":
            result = [str(p) for p in pipeline.generate_conditions(config, args.conditions)]
        elif args.command == "train":
            result = [str(p) for p in pipeline.train(config, args.methods, args.seeds or config["experiment"]["seeds"])]
        elif args.command == "evaluate":
            result = [str(p) for p in pipeline.evaluate(
                config, args.methods, args.seeds or config["experiment"]["seeds"], args.conditions)]
        elif args.command == "benchmark":
            result = pipeline.benchmark(config, args.method, args.seed, args.condition)
        elif args.command == "analyze":
            result = pipeline.analyze(config)
        elif args.command == "baseline-summary":
            result = pipeline.baseline_spread(config)
        elif args.command == "smoke":
            from .smoke import run_smoke
            result = run_smoke(config, args.output, train_models=args.train, input_dir=args.input)
        else:
            result = pipeline.run_experiment(config)
        print(json.dumps(result, indent=2, ensure_ascii=False, default=str))
    except (FileNotFoundError, ValueError, RuntimeError, OSError) as error:
        print(f"Ошибка: {error}", file=sys.stderr)
        raise SystemExit(1) from error
