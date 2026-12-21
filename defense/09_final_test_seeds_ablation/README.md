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

Full V5 3-seed results (paper Table 3, 0.8174) are **not** in this repo or in the stash folders checked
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
Missing: R101 seeds 36/85 (`seed{36,85}_rtdetr101_warmup/`): local logs are mid-training snapshots;
download the final `results.csv` + `val_map.csv` from Camber and rerun the script.
