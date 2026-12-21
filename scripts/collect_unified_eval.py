"""Gom kết quả đợt chấm thống nhất (protocol cbb3584206) thành bảng cho paper/defense.

Đầu vào: defense/09_final_test_seeds_ablation/results/unified_v5_full/raw/summary_long.csv
Đầu ra (cùng thư mục cha):
  main_3seed_<label_set>.csv  mean ± SD 3 seed, chọn checkpoint giống Table 3 của paper
  per_class_seed42_<label_set>.csv  AP50 / AP50-95 từng lớp, 12 checkpoint seed 42
"""
import csv
import statistics as st
from pathlib import Path

BASE = Path(__file__).resolve().parents[1] / 'defense/09_final_test_seeds_ablation/results/unified_v5_full'
CLASSES = ['insulator', 'insulator_broken', 'insulator_flashover', 'bird_nest', 'foreign_object', 'broken_strand']
ARCHS = ['yolo11n', 'yolo11m', 'yolo26n', 'yolo26m', 'rtdetr50', 'rtdetr101']
METRICS = ['P', 'R', 'F1', 'mAP50', 'mAP50_95', 'MEAN5_AP50']


def run_id(arch, train, seed):
    # Seed 42 curated: YOLO lấy best.pt (fitness), RT-DETR lấy epoch 15 chọn tay — đúng như Table 3.
    if seed != 42:
        return f's{seed}_{"raw" if train == "Raw" else "curated"}_{arch}'
    if train == 'Raw':
        return f's42_raw_{arch}'
    return f's42_fn_{"hand" if arch.startswith("rtdetr") else "best"}_{arch}'


rows = list(csv.DictReader((BASE / 'raw/summary_long.csv').open(encoding='utf-8')))
by_key = {(r['run_id'], r['label_set']): r for r in rows}

for label in sorted({r['label_set'] for r in rows}):
    with (BASE / f'main_3seed_{label}.csv').open('w', newline='') as f:
        w = csv.writer(f)
        w.writerow(['model', 'train'] + [f'{m}_{s}' for m in METRICS for s in ('mean', 'sd')])
        for arch in ARCHS:
            for train in ('Raw', 'Curated'):
                g = [by_key[run_id(arch, train, s), label] for s in (36, 42, 85)]
                vals = []
                for m in METRICS:
                    x = [float(r[m]) for r in g]
                    vals += [round(st.mean(x), 4), round(st.stdev(x), 4)]
                w.writerow([arch, train] + vals)
    with (BASE / f'per_class_seed42_{label}.csv').open('w', newline='') as f:
        w = csv.writer(f)
        w.writerow(['model', 'train'] + [f'{k}_{c}' for c in CLASSES for k in ('AP50', 'AP50_95')])
        for arch in ARCHS:
            for train in ('Raw', 'Curated'):
                r = by_key[run_id(arch, train, 42), label]
                w.writerow([arch, train] + [round(float(r[f'{k}_{c}']), 4) for c in CLASSES for k in ('AP50', 'AP50_95')])
print('wrote tables for', sorted({r['label_set'] for r in rows}))
