# Фиксированное разбиение KITTI

- `chen_train.txt`: 3712 ID из `train.txt`.
- `chen_test.txt`: 3769 ID из `val.txt`; эта часть используется как тест исследования.

Источник: https://github.com/sshaoshuai/PointRCNN/tree/master/data/KITTI/ImageSets

Это общепринятое разбиение размеченных 7481 кадров KITTI, а не официальный закрытый test. Внутренняя валидация (10%, seed 0) выделяется только из `chen_train.txt`. ID и контрольные суммы исходников и итоговых списков записываются командой `prepare`.

`kitti_raw_frames.csv` связывает 7481 detection ID с исходной поездкой и номером кадра. Источник — [официальный KITTI object devkit](https://s3.eu-central-1.amazonaws.com/avg-kitti/devkit_object.zip). Для detection ID i берётся элемент i перестановки `train_rand.txt`, затем строка с этим номером (с 1) в `train_mapping.txt`. Пример из devkit: ID 000000 относится к поездке 2011_09_28_drive_0106_sync, кадр 48.

```bash
python scripts/audit_splits.py
python scripts/audit_splits.py --devkit /path/to/devkit_object.zip
```

Второй вызов сверяет все строки с оригиналом. В `validation/split_audit/` лежат исходы этой проверки и SHA архива и обоих файлов карты. Train/validation/test не имеют общих кадров. 55 поездок общие для train и validation. Ни одна из 45 тестовых поездок не встречается в других частях.
