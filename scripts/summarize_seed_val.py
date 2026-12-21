"""Tóm tắt val tại checkpoint best.pt cho seed 36/85 (chỉ run đủ 50 epoch).

YOLO: best.pt = epoch có val mAP50-95 cao nhất (fitness Ultralytics 8.4.172).
RT-DETR: best.pt = epoch có val loss thấp nhất; metric lấy từ val_map.csv cùng epoch.
"""
import csv
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1] / 'defense/camber_logs/finding_seed'
OUT = Path(__file__).resolve().parents[1] / 'defense/09_final_test_seeds_ablation/results/seeds_val_best_checkpoint.csv'
EPOCHS = 50
# Thư mục run cuối cùng dùng để chấm test (các thư mục ddpfix/dnfix/bnfix là run hỏng, bỏ).
SOURCES = {'yolo': ['seed36', 'seed85'],
           'rtdetr50': ['seed36_rtdetr_officialfix', 'seed85_rtdetr_officialfix'],
           'rtdetr101': ['seed36_rtdetr101_warmup', 'seed85_rtdetr101_warmup']}


def rows(path):
    with path.open(encoding='utf-8') as f:
        return [{k.strip(): v for k, v in r.items()} for r in csv.DictReader(f)]


def yolo_row(run_dir):
    data = rows(run_dir / 'results.csv')
    if len(data) < EPOCHS:
        return None
    best = max(data, key=lambda r: float(r['metrics/mAP50-95(B)']))
    return dict(rule='max val mAP50-95', best_epoch=int(float(best['epoch'])),
                val_mAP50=float(best['metrics/mAP50(B)']), val_mAP50_95=float(best['metrics/mAP50-95(B)']))


def rtdetr_row(run_dir):
    loss, vmap = run_dir / 'results.csv', run_dir / 'val_map.csv'
    if not (loss.is_file() and vmap.is_file()) or len(rows(loss)) < EPOCHS:
        return None
    best = min(rows(loss), key=lambda r: float(r['val_loss']))
    m = {r['epoch']: r for r in rows(vmap)}.get(best['epoch'])
    if m is None:
        return None
    return dict(rule='min val loss', best_epoch=int(best['epoch']),
                val_mAP50=float(m['map50']), val_mAP50_95=float(m['map50_95']))


out, missing = [], []
for family, dirs in SOURCES.items():
    for d in dirs:
        seed = d[4:6]
        for run_dir in sorted((ROOT / d).glob('*_*')):
            model = run_dir.name.split('_', 1)[1]
            is_yolo = family == 'yolo' and model.startswith('yolo')
            is_rt = family != 'yolo' and model == {'rtdetr50': 'rtdetr50', 'rtdetr101': 'rtdetr100'}[family]
            if not (is_yolo or is_rt):
                continue
            r = yolo_row(run_dir) if is_yolo else rtdetr_row(run_dir)
            if r is None:
                missing.append(f'{d}/{run_dir.name}')
                continue
            out.append(dict(seed=seed, regime=run_dir.name.split('_')[0], model=model, **r))

with OUT.open('w', newline='', encoding='utf-8') as f:
    w = csv.DictWriter(f, fieldnames=list(out[0]))
    w.writeheader()
    w.writerows(sorted(out, key=lambda r: (r['model'], r['regime'], r['seed'])))
print(f'{len(out)} run -> {OUT}')
print('Thiếu log đủ 50 epoch (cần tải lại từ Camber):', missing or 'không')
sys.exit(0)
