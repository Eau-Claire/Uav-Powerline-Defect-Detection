# data/ (not committed)

Datasets used for the defense. Bulky files are ignored by git; each one has a copy on Camber stash.

| Path | Content | Images / boxes | Stash source |
|---|---|---|---|
| `finding_nemo_raw_6cls/` | Raw training data (six merged sources) | train 18,334 / 25,807; val 2,272 / 2,903 | — |
| `finding_nemo_human_reviewed_6cls_20261101.tar.gz` | Curated training data (eight rules + human-reviewed cross-labelling) | train 17,903 / 25,811; val 2,271 / 3,204 | `finding_nemo/finding_nemo_human_reviewed_6cls_20261101.tar.gz` (sha256 in `.sha256`) |
| `test_v5_full/` | Full V5 test | 1,931 / 2,769 | `finding_nemo/audits/finding_nemo_test_audit_v5_bundle.tar` |
| `test_v5_operational/` | Operational V5 test (Full V5 minus 60 images with a box side < 8 px) | 1,871 / 2,467 | same bundle |
| `test_v1_original_labels/` | `test_main_v1`, original labels (robustness check) | 1,931 / 2,562 | same bundle |
| `label_audit/` | curation inputs and human review decisions (tracked) | — | — |

The V5 bundle sha256 is `5b9c59dea1b5b7d0257a3cb938eb9f9a7a7ad9c304c8bb95b2e3b7a91d3ce51a`.
Each test folder has a `dataset.yaml` whose `path` points to this machine; edit it after copying elsewhere.
Manifests and freeze records for the test sets stay in `benchmakring_transmission_line_defect_model/data/`.
