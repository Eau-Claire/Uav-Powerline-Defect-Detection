# Final test: seeds 36/42/85 + ablation (TEST set only, no validation numbers)

All numbers here are on the **test** bundle
`stash://bunpmc/projects/finding_nemo/audits/finding_nemo_test_audit_v5_bundle.tar`, evaluated with ultralytics 8.4.172.
Models were trained on `finding_nemo_human_reviewed_6cls_20261101.tar.gz` (train/val split only).

| File | Test set | Content |
|---|---|---|
| `results/seeds_runs.csv` | Operational V5 (1,871 img / 2,467 box) | per seed x regime x model |
| `results/seeds_summary.csv` | Operational V5 | mean ± std over seeds 36/42/85 |
| `results/ablation_summary.csv` | Full V5 (1,931 / 2,769) and Operational V5 | rule ablation, YOLO26m |
| `results/*.json` | as named | raw metric dumps |

Full V5 3-seed results (paper Table 3, 0.8174) are in `results/unified_v5_full/` (see FINAL section below); they were not in the stash folders first checked
(`finding_seed/defense_1_2_multiseed_results`, `defense_1_1_final_test_results`); only Operational V5 has 3 seeds.

## Checkpoint (`best.pt`) selection, validation set only
- Seed 42 (manual, from Camber checkpoints synced every 5 epochs): YOLO = best val mAP50 among synced epochs; RT-DETR = best val mAP50-95 among synced epochs.
- Seeds 36/85 YOLO: Ultralytics 8.4.172 `best.pt` = best val mAP50-95 (fitness).
- Seeds 36/85 RT-DETR: custom loop `best.pt` = lowest val loss (`best_map.pt` = best val mAP50, saved but not used for scoring).
Raw and curated arms always use the same rule.

## Validation at the scored checkpoint (`results/seeds_val_best_checkpoint.csv`)
Built by `scripts/summarize_seed_val.py` from `defense/camber_logs/finding_seed/`, only for runs with all 50 epochs logged.
Raw and curated use **different validation sets** (raw 2,272 img / 2,903 box; curated 2,271 / 3,204), so val numbers
are for checkpoint selection only; raw vs curated is compared on the shared test set.
Missing: R101 seed 85 (`seed85_rtdetr101_warmup/`): local logs are mid-training snapshots (raw 30, curated 3 epochs);
download the final `results.csv` + `val_map.csv` from Camber and rerun the script.

## FINAL: Full V5, 3 seeds, unified evaluator (`results/unified_v5_full/`)
Source: Google Sheet `TAIMMA2027_Benchmark_Revision` (tabs "Unified V5 *"), protocol `cbb3584206`,
`stash://bunpmc/projects/finding_nemo/eval/test_main_v5_unified_eval_20261208/pcbb3584206`; 58/58 runs, bundle sha256 5b9c59de…ce51a,
Ultralytics 8.4.172 + transformers 5.20.2, 640 px, conf 0.001, max det 300. This is the source of paper Table 3
(curated YOLO26m 0.8174 ± 0.0082).
- `runs.csv`, `pairs.csv`, `ablation.csv`, `protocol.csv`: copied from the sheet.
- `mean_sd_recomputed.csv`: recomputed from `runs.csv` (main checkpoints only). The sheet's "Unified V5 mean SD" tab
  has misaligned formulas (e.g. yolo11n raw 0.7818 vs true 0.7321); do not use it.
- Caveats: seed-42 RT-DETR raw checkpoint rule is unverified; curated yolo11n is below raw on mAP50 at seeds 36 and 85
  (−0.23, −0.12 pp) although mAP50-95 is higher.

### Raw evaluator output (`results/unified_v5_full/raw/`)
Downloaded from the stash path above: `summary_long.csv` (58 runs x 3 label sets: `v5_full`, `op_min8_v5`, `v1_original`,
with per-class AP), `manifest.json`, `protocol.json`, `env.json`, per-run `metrics.json`. `predictions.npz` (≈200 MB) is
gitignored. `scripts/collect_unified_eval.py` builds `main_3seed_<label_set>.csv` (Table-3 checkpoint picks) and
`per_class_seed42_<label_set>.csv`.
Note: on `v1_original` (original labels, same 1,931 images) Raw has higher mean mAP50 than Curated for 5 of 6 models;
the Full/Operational V5 gain is driven mainly by the insulator class (215 model-proposed boxes).
