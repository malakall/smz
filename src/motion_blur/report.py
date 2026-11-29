"""Таблицы и графики по сохранённым метрикам."""

from __future__ import annotations

from pathlib import Path
from typing import Any


def _percent(value: float | None) -> str:
    return "—" if value is None else f"{100 * value:.2f}"


def generate_report(analysis: dict[str, Any], output_dir: str | Path) -> Path:
    """Записывает отчёт в Markdown и строит графики Recall."""
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    statuses = {"confirmed": "подтверждена по заданным критериям", "not_confirmed": "не получила подтверждения", "inconclusive": "неопределённый результат по допуску AP50", "incomplete": "недостаточно запусков для проверки", "synthetic_only": "не проверялась: синтетическая проверка кода"}
    lines = [
        "# Результаты эксперимента по устойчивости детекции к размытию", "",
        f"Обработано файлов оценивания: {analysis['evaluation_count']}. "
        + ("Основные сравнения выполнены." if analysis["status"] == "complete" else "Набор основных сравнений неполный."), "",
        "Этот отчёт сформирован по сохранённым измерениям. Полноценная проверка гипотез требует запусков на согласованной тестовой выборке KITTI.", "",
        "## Проверка гипотез", "",
    ]
    if analysis.get("data_status") == "synthetic_smoke":
        lines[2:2] = ["**СИНТЕТИЧЕСКАЯ ПРОВЕРКА КОДА. Эти числа не являются результатами исследования на KITTI и не подтверждают исследовательские гипотезы.**", ""]
    for name, hypothesis in analysis["hypotheses"].items():
        lines.append(f"- {name}: {statuses[hypothesis['status']]}.")
    ap = analysis["hypotheses"]["H2"].get("clean_AP50")
    if ap is not None:
        ap_status = {"noninferior": "неухудшение подтверждено", "inferior": "потеря превышает допуск",
                     "inconclusive": "интервал пересекает границу допуска"}[ap["status"]]
        lines.extend(["", f"Резкие кадры, AP50(P1) − AP50(B0): {_percent(ap['effect'])} п. п. "
                      f"Парный 95 % ДИ [{_percent(ap['ci_lower'])}, {_percent(ap['ci_upper'])}] п. п. "
                      f"Граница {_percent(ap['margin'])} п. п. По этому критерию {ap_status}."])
    units = {"original_drive": "исходные поездки", "synthetic_group": "искусственные группы",
             "synthetic_frame": "искусственные кадры"}
    lines.extend(["", f"Единица бутстрепа — {units[analysis['resampling_unit']]}. "
                  f"Число единиц: {analysis['resampling_groups']}."])
    lines.extend(["", "## Измеренные метрики", "", "Recall, AP50 и Precision приведены в процентах как среднее ± стандартное отклонение по seed (ddof=1). Знак — означает, что разброс по одному запуску не оценивается.", "", "| Метод | v, км/ч | t, мс | Seed | N | Recall ± SD | AP50 ± SD | Precision ± SD |", "|---|---:|---:|---|---:|---:|---:|---:|"])
    for row in analysis["summary_rows"]:
        lines.append(f"| {row['method']} | {row['speed_kmh']:g} | {row['exposure_ms']:g} | {', '.join(map(str, row['seeds']))} | {row['N']} | {_percent(row['recall_mean'])} ± {_percent(row['recall_std'])} | {_percent(row['AP50_mean'])} ± {_percent(row['AP50_std'])} | {_percent(row['precision_mean'])} ± {_percent(row['precision_std'])} |")
    if not analysis["summary_rows"]:
        lines.extend(["", "Измерений нет; таблица не заполнена."])
    lines.extend(["", "## Recall по расстояниям", "", "Пустой диапазон обозначен знаком —. Число N — количество оцениваемых объектов, одинаковое для seed.", "", "| Метод | v, км/ч | t, мс | 0–20 м, Recall / N | 20–40 м, Recall / N | ≥40 м, Recall / N |", "|---|---:|---:|---:|---:|---:|"])
    for row in analysis["summary_rows"]:
        cells = [f"{_percent(row['by_distance'][band]['recall_mean'])} / {row['by_distance'][band]['N']}" for band in ("0-20", "20-40", "40+")]
        lines.append(f"| {row['method']} | {row['speed_kmh']:g} | {row['exposure_ms']:g} | {' | '.join(cells)} |")
    lines.extend(["", "## Задержка обработки", ""])
    timings = analysis.get("latency_rows", [])
    if timings:
        lines.extend(["Медиана по повторным прогонам всей выборки; единица измерения — мс/кадр. Условия и устройство указаны для каждой записи. Дисковое чтение не входит в измерение.", "", "| Метод | Seed | Условие | Устройство | Восстановление | Детектор | Всего |", "|---|---:|---|---|---:|---:|---:|"])
        for row in timings:
            timing = row["median_ms"]
            lines.append(f"| {row['method']} | {row['seed']} | {row['condition']} | {row.get('device', '—')} | {timing['deblur_ms']:.3f} | {timing['detector_ms']:.3f} | {timing['total_ms']:.3f} |")
    else:
        lines.append("Замеры задержки не переданы. Скорость работы методов пока не оценена.")
    lines.extend(["", "## Парные сравнения", "", "Эффект и доверительный интервал приведены в процентных пунктах.", "", "| Сравнение | Эффект | 95% ДИ | Минимальный эффект | Кластерное p Holm по seed | Итог |", "|---|---:|---|---:|---|---|"])
    for row in analysis["comparisons"]:
        ps = "; ".join(f"{s['seed']}: {s['p_holm']:.4g}" for s in row["by_seed"])
        lines.append(f"| {row['label']} | {_percent(row['effect'])} | [{_percent(row['ci_lower'])}; {_percent(row['ci_upper'])}] | {_percent(row['threshold'])} | {ps} | {statuses[row['status']]} |")
    if analysis["missing"]:
        lines.extend(["", "## Недостающие сравнения", ""])
        for item in analysis["missing"]:
            lines.append(f"- {item['comparison']}: нет полной пары для seed {', '.join(map(str, item['missing_seeds']))}.")
    lines.extend(["", "## Интерпретация и ограничения", ""])
    lines.extend(f"- {note}" for note in analysis["notes"])
    lines.extend(["", "## Обсуждение", "", "Объяснение причин наблюдаемых различий, сопоставление с литературой и границы применимости необходимо написать после проверки таблиц и качественных примеров. Автоматический отчёт не приписывает причинную интерпретацию измеренным различиям.", ""])
    path = output / "report.md"
    path.write_text("\n".join(lines), encoding="utf-8")
    _plot_curves(analysis, output)
    return path


def _plot_curves(analysis: dict[str, Any], output: Path) -> None:
    if not analysis["summary_rows"]:
        return
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    for exposure in (20, 33):
        fig, ax = plt.subplots(figsize=(7.4, 4.6), layout="constrained")
        any_points = False
        for method in ("B0", "P1", "P2", "P3"):
            points = [r for r in analysis["summary_rows"] if r["method"] == method and r["recall_mean"] is not None and (r["exposure_ms"] == exposure or r["speed_kmh"] == 0)]
            points.sort(key=lambda r: r["speed_kmh"])
            unique = {p["speed_kmh"]: p for p in points}
            points = list(unique.values())
            if points:
                any_points = True
                ax.errorbar([p["speed_kmh"] for p in points], [100 * p["recall_mean"] for p in points], yerr=[100 * (p["recall_std"] or 0) for p in points], marker="o", capsize=3, label=method)
        if any_points:
            ax.set(xlabel="Relative transverse speed (km/h)", ylabel="Recall (%)", title=f"Exposure {exposure} ms; error bars: SD over training seeds", ylim=(0, 100))
            ax.grid(alpha=0.25)
            ax.legend()
            fig.savefig(output / f"recall_{exposure}ms.png", dpi=180)
        plt.close(fig)
