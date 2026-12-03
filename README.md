# Эксперимент по размытию и детекции транспортных средств

Реализация эксперимента с YOLOv8s на KITTI. Протокол сравнивает B0, P1, P2 и P3 на трёх seed и в 13 условиях скорости и экспозиции. [Протокол эксперимента](docs/PROTOCOL.md)

Реализация проверена на искусственном наборе и коротким прогоном YOLOv8s и DeblurGAN-v2 на реальных кадрах KITTI. Основной эксперимент предстоит выполнить.

## Условия сравнения

1. P1 и P2 применяются к исходному изображению до изменения размера и mosaic.
2. В каждом тестовом кадре скорость одинакова для всех транспортных средств. Длина следа зависит от расстояния до камеры.
3. Вероятность аугментации P1/P2 фиксирована: 0,5; чувствительность не исследуется.

Для H2 отдельно проверяется допуск AP50 на резких изображениях. Предсказания с одинаковым confidence учитываются вместе на одном пороге и в точечной оценке, и в бутстрепе. Доверительные интервалы строятся по исходным поездкам.

## Установка

Нужен Python 3.10–3.12. Для полного опыта и сопоставимых замеров задержки используйте один GPU, поддерживаемый установленной версией PyTorch. Производитель и модель не заданы; фактическое оборудование указывается в отчёте. Локально можно проверить код на CPU.

В конфигурации `device: auto` выбирает доступное устройство. Можно указать устройство явно; обучение и оценка используют одно устройство. Совместимость выбранной среды со всеми моделями необходимо проверить перед длительным запуском.

**macOS и Linux**

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m pip install --no-deps -e .
motion-blur doctor
```

**Windows PowerShell**

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m pip install --no-deps -e .
.\.venv\Scripts\python.exe -m motion_blur doctor
```

`requirements.txt` фиксирует прямые и транзитивные зависимости для разных платформ. Не обновляйте Ultralytics отдельно: адаптер проверен с 8.3.0. После изменения кода или параметров используйте новый каталог результатов: контрольные суммы защищают от смешивания запусков.

Для Colab есть [notebooks/experiment_colab.ipynb](notebooks/experiment_colab.ipynb): загрузка проекта, подключение файлов KITTI и весов, последовательные этапы и сохранение результатов.

## Техническая проверка без KITTI

```bash
python -m pytest -q
ruff check src tests scripts
python scripts/audit_splits.py
python scripts/verify_bundle.py
motion-blur smoke --train --input validation/technical/input --output artifacts/smoke_training
```

Последняя команда читает 22 приложенных искусственных кадра в формате KITTI, выделяет 14/2/6 на train/val/test, генерирует три условия и выполняет по одной CPU-эпохе B0/P1/P2. Здесь используется случайно инициализированная YOLOv8n с входом 128 и одним seed.

Сценарий `verify_bundle.py` использует сохранённые предсказания и исходные аннотации. Он пересчитывает 18 файлов метрик, восстанавливает пул P2 по train и строит примеры. [Перечень материалов и команды](validation/README.md)

## Подготовка реальных входов

С официальной страницы [KITTI Object Detection](https://www.cvlibs.net/datasets/kitti/eval_object.php?obj_benchmark=2d) нужны архивы цветных изображений, разметки и калибровки. Используется **размеченная training-часть**; официальный закрытый test скачивать для исследования не нужно, если источник позволяет получить training отдельно.

```text
data/kitti/training/
  image_2/000000.png ...
  label_2/000000.txt ...
  calib/000000.txt ...
```

В `splits/` находятся фиксированные списки 3712/3769 и проверенная карта исходных поездок из официального KITTI devkit. Внутренние 10 % валидации выделяются только из 3712 кадров. Тест из 45 поездок не пересекается с обучением и валидацией по ID и поездкам. Между обучением и валидацией общие 55 поездок. Полное соответствие кадров и исходных поездок сохранено. [PointRCNN ImageSets](https://github.com/sshaoshuai/PointRCNN/tree/master/data/KITTI/ImageSets) · [Аудит разбиения](validation/split_audit/audit.json)

Для карты `splits/kitti_raw_frames.csv` Git сохраняет LF даже при `core.autocrlf=true`. Если среда запрещает символьные ссылки, подготовка датасета и резкого условия копирует исходные PNG. Сценарий проверки чистого клона на Windows запускается через GitHub Actions. [Проверка Windows](.github/workflows/windows-check.yml)

Для P3:

```bash
git clone https://github.com/VITA-Group/DeblurGANv2.git external/DeblurGANv2
git -C external/DeblurGANv2 checkout "$(cat docs/deblurgan_commit.txt)"
```

Скачайте GoPro-веса `fpn_inception.h5` и положите их в `weights/fpn_inception.h5`. Программа проверяет совместимость весов с архитектурой и сохраняет SHA исходника модели и весов. Источник файла указан в таблице **Pre-trained models**. [Репозиторий DeblurGAN-v2](https://github.com/VITA-Group/DeblurGANv2#pre-trained-models)

YOLOv8s COCO (`yolov8s.pt`) загружается штатным механизмом Ultralytics при первом обучении, если файла нет. Для офлайн-запуска заранее положите официальный файл в корень проекта. Его SHA сохраняется в метаданных обучения.

В `configs/experiment.yaml` можно изменить пути и устройство. Научные параметры согласованного основного опыта защищены от случайного изменения. Для полноразмерного кэша 12 размытых вариантов потребуется дополнительное место сверх KITTI; программа проверяет место перед генерацией каждого условия.

## Короткий прогон на GPU

Скрипт `scripts/run_kitti_pilot.py` использует 60 кадров из обучающей части, YOLOv8s COCO, вход 640 и батч 16. Для B0, P1 и P2 выполняет по три батча, затем оценивает B0/P1/P2/P3 на резких кадрах и при 90 км/ч, 20 мс. Версии, хеши, замеры памяти, объём кэша и команда повторного запуска приведены в отчёте. [Результаты короткого прогона](validation/kitti_pilot/README.md)

## Основной эксперимент по этапам

Все команды запускайте из корня проекта. Пути к настройкам можно передать как `motion-blur --config /path/config.yaml ...`.

```bash
# Подготовка: исходные данные, метки, разбиение, train-only распределение P2.
motion-blur prepare

# Одна общая резкая выборка и 12 размытых; PNG и контрольные суммы.
motion-blur corrupt

# Сначала baseline: измерить разброс до обучения остальных вариантов.
motion-blur train --methods B0 --seeds 0 1 2
motion-blur evaluate --methods B0 --seeds 0 1 2
motion-blur baseline-summary

# Ещё шесть обучений; P3 повторно использует B0 и не обучается.
motion-blur train --methods P1 P2 --seeds 0 1 2

# Остальные варианты: вместе с B0 получится 4 × 3 × 13 оценок.
motion-blur evaluate --methods P1 P2 P3 --seeds 0 1 2

# Десять прогревов и пять полных проходов резкой выборки для каждого варианта.
for method in B0 P1 P2 P3; do
  for seed in 0 1 2; do
    motion-blur benchmark --method "$method" --seed "$seed"
  done
done

# Проверка H1–H3, отчёт и графики.
motion-blur analyze
```

Отчёт основной серии сохраняется в `artifacts/experiment/analysis/report.md`.
