I
Запускайте из корня распакованного проекта после установки по README.

```bash
python -m pytest -q
ruff check src tests scripts
python scripts/audit_splits.py
python scripts/verify_bundle.py
motion-blur smoke --train --input validation/technical/input --output artifacts/reproduced_smoke
```

Первые четыре команды не загружают внешние веса. Последняя заново обучает три маленькие модели. Для точного пересчёта метрик используйте `verify_bundle.py`, который работает с приложенными предсказаниями. При новом обучении на другом оборудовании или в другой среде отдельные численные значения могут отличаться.

| Материал | Содержимое |
|---|---|
| `pytest.txt`, `ruff.txt` | Журналы 142 тестов и проверки Ruff |
| `smoke_training.log`, `smoke_result.json` | Журнал обучения и краткие итоги CPU-прогона |
| `technical/input/` | 22 PNG, исходные аннотации и калибровка в формате KITTI, исходные списки |
| `technical/saved/` | 3 условия, 9 файлов сырых предсказаний, 18 файлов метрик, замеры B0/P1/P2 на CPU, итоговые списки, метки YOLO, пул P2 и метаданные обучения |
| `technical/replay/replay.json` | Совпадение 18 пересчитанных файлов с сохранёнными |
| `technical/replay/p2.json` | Состав train, SHA воспроизведённого пула и длина, которую взял P2 |
| `technical/replay/examples/` | Проверки DontCare, дубликатов и пустых кадров. PNG и числовые проверки направления, границы, рамок и перекрытия |
| `technical/replay/analysis/` | Демонстрация статистики с тремя искусственными группами из шести кадров. Статус гипотез `synthetic_only` |
| `split_audit/` | 3341/371/3769 ID, соответствие каждого кадра исходной поездке и проверка пересечений |
| `kitti_annotation_audit.json` | Проверка официальной разметки и калибровки для 7481 кадра и реальный пул P2. Приведены SHA обоих архивов, числа объектов и шесть сильно усечённых ТС с Z ≤ 0 |
| `environment.json` | Среда CPU-проверки искусственных входов |
| `checkout_check.json` | Сверка файла карты и аудит чистой выгрузки при `core.autocrlf=true` |
| `kitti_pilot/` | Отчёт о коротком GPU-прогоне на 60 реальных кадрах, журнал, метрики, хеши весов и замеры ресурсов |

Регрессия AP50 проверяет случай с одним TP и одним FP с одинаковым confidence. При обработке на одном пороге точечный AP50, AP50 при удвоенной кратности и AP50 при буквальном повторении кадра равны 0,500. Отдельная регрессия запрещает создание символьных ссылок и проверяет копии исходных PNG. В чистой выгрузке с `core.autocrlf=true` на macOS прошли аудит карты KITTI и повторный GPU-прогон. Нативную проверку Windows запускает [сценарий GitHub Actions](../.github/workflows/windows-check.yml).

Абсолютные пути внутри журналов и манифестов фиксируют место исходного запуска. Сценарий проверки читает файлы относительно распакованного комплекта через `--input` и `--saved`. Чекпойнты технического обучения и реальные изображения KITTI в архив не включены. Подготовленные выходы можно создать заново указанной командой.

Проверку аннотаций можно воспроизвести отдельно от загрузки изображений и обучения. Пул пересобирается только по 3341 кадру train. JSON содержит контрольную сумму 116264 длин ядер.

```bash
python scripts/audit_kitti_annotations.py --labels /path/to/data_object_label_2.zip --calib /path/to/data_object_calib.zip
```

[Официальный архив разметки](https://s3.eu-central-1.amazonaws.com/avg-kitti/data_object_label_2.zip) · [Официальный архив калибровки](https://s3.eu-central-1.amazonaws.com/avg-kitti/data_object_calib.zip)

## Источники внешних весов

- YOLOv8s COCO, `yolov8s.pt` (22 588 772 байта). SHA-256 `1f47a78bf100391c2a140b7ac73a1caae18c32779be7d310658112f7ac9aa78a`. [Официальный файл Ultralytics v8.3.0](https://github.com/ultralytics/assets/releases/download/v8.3.0/yolov8s.pt)
- DeblurGAN-v2 FPN-Inception GoPro, `weights/fpn_inception.h5` (244 480 361 байт). SHA-256 `0ab85a0419534bca6c8bee65eff3c163313e647b4577d493d679aa31169b0eea`. Код закреплён на коммите `c16bd9f5be63885389a57202c74023531d9ca086`. [Файл весов](https://drive.google.com/uc?id=1UXcsRVW-6KF23_TNzxw-xC0SzaMfXOaR) · [README авторов с источником](https://github.com/VITA-Group/DeblurGANv2/blob/c16bd9f5be63885389a57202c74023531d9ca086/README.md)

После подготовки репозитория и весов по README:

```bash
python scripts/check_pretrained.py --p3-forward
```

Сценарий сверяет оба файла весов и запускает FPN-Inception на `test_img/000027.png` из закреплённого репозитория. В `pretrained_recheck.json` сохранена свежая проверка размеров и типа выхода. В `coco_weights.json` и `p3_pretrained.json` приведены подробности исходных проверок. Этот одиночный вызов P3 относится к технической проверке, а исследовательская задержка измеряется отдельно по полному протоколу.
