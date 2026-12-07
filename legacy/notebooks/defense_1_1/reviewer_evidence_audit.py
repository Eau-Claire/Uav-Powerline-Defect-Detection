# %% [markdown]
# # Defense 1.1 - reviewer evidence audit
#
# Notebook này chỉ đọc dữ liệu và log thật trong repo. Ô nào không đủ dữ liệu sẽ
# trả về `MISSING`, không nội suy và không tạo số liệu giả cho paper.

# %%
from __future__ import annotations

import csv
import json
import re
from collections import Counter
from pathlib import Path

REPO_ROOT = Path.cwd()
if not (REPO_ROOT / "defense").is_dir():
    REPO_ROOT = Path(__file__).resolve().parents[3]

OUTPUT_DIR = REPO_ROOT / "defense" / "09_reviewer_response"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

CLASS_NAMES = {
    0: "insulator",
    1: "insulator_broken",
    2: "insulator_flashover",
    3: "bird_nest",
    4: "foreign_object",
    5: "broken_strand",
}


# %% [markdown]
# ## 1. Kiểm kê các tập dữ liệu đang có trên máy

# %%
def count_yolo_split(dataset_root: Path, split: str) -> dict[str, object]:
    image_dir = dataset_root / "images" / split
    label_dir = dataset_root / "labels" / split
    if not image_dir.is_dir() or not label_dir.is_dir():
        return {"status": "MISSING", "images": None, "boxes": None, "classes": {}}

    image_suffixes = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
    image_count = sum(path.suffix.lower() in image_suffixes for path in image_dir.iterdir())
    class_counts: Counter[str] = Counter()
    box_count = 0

    for label_path in label_dir.glob("*.txt"):
        for line in label_path.read_text(encoding="utf-8").splitlines():
            values = line.split()
            if not values:
                continue
            class_id = int(float(values[0]))
            class_counts[CLASS_NAMES.get(class_id, f"class_{class_id}")] += 1
            box_count += 1

    return {
        "status": "AVAILABLE",
        "images": image_count,
        "boxes": box_count,
        "classes": dict(sorted(class_counts.items())),
    }


dataset_candidates = {
    "raw": REPO_ROOT / "benchmakring_transmission_line_defect_model" / "data" / "raw",
    "curated": REPO_ROOT / "benchmakring_transmission_line_defect_model" / "data" / "finding_nemo_human_reviewed_6cls",
    "test_v5": REPO_ROOT / "benchmakring_transmission_line_defect_model" / "data" / "test_main_v5_full_consensus_assisted",
    "test_operational_v5": REPO_ROOT / "benchmakring_transmission_line_defect_model" / "data" / "test_operational_min8_v5_full_consensus_assisted",
}

dataset_inventory = {
    name: {
        split: count_yolo_split(path, split)
        for split in ("train", "val", "test")
    }
    for name, path in dataset_candidates.items()
}
(OUTPUT_DIR / "dataset_inventory.json").write_text(
    json.dumps(dataset_inventory, indent=2, ensure_ascii=False),
    encoding="utf-8",
)
dataset_inventory


# %% [markdown]
# ## 2. Kiểm tra bằng chứng reviewer và khả năng tính agreement

# %%
def inspect_review_file(path: Path) -> dict[str, object]:
    if not path.is_file():
        return {"status": "MISSING", "path": path.as_posix()}

    with path.open(encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    fields = list(rows[0]) if rows else []
    reviewer_fields = [field for field in fields if "reviewer" in field.lower() or "annotator" in field.lower()]
    reviewers = set()
    for row in rows:
        for field in reviewer_fields:
            if row.get(field):
                reviewers.add(row[field].strip())

    agreement_status = "AVAILABLE" if len(reviewers) >= 2 else "MISSING"
    return {
        "status": "AVAILABLE",
        "path": path.relative_to(REPO_ROOT).as_posix(),
        "rows": len(rows),
        "fields": fields,
        "reviewer_fields": reviewer_fields,
        "reviewer_count": len(reviewers),
        "inter_reviewer_agreement": agreement_status,
    }


review_files = [
    REPO_ROOT / "data" / "label_audit" / "review_decisions.csv",
    REPO_ROOT / "defense" / "04_seed42_other_evals" / "results" / "targeted_audit_test_main_v1_nms50" / "review_progress.csv",
]
review_evidence = [inspect_review_file(path) for path in review_files]
(OUTPUT_DIR / "review_evidence.json").write_text(
    json.dumps(review_evidence, indent=2, ensure_ascii=False),
    encoding="utf-8",
)
review_evidence


# %% [markdown]
# ## 3. Gom phiên bản PyTorch/CUDA từ log thật

# %%
VERSION_PATTERN = re.compile(
    r"(?:torch|pytorch)[^\n]{0,40}?(\d+\.\d+(?:\.\d+)?(?:\+cu\d+)?)|CUDA[^\n]{0,20}?(\d+\.\d+)",
    re.IGNORECASE,
)


def collect_environment_versions(root: Path) -> list[dict[str, str]]:
    rows: list[dict[str, str]] = []
    for path in root.rglob("*"):
        if not path.is_file() or path.suffix.lower() not in {".log", ".txt", ".yaml", ".json"}:
            continue
        if path.stat().st_size > 5_000_000:
            continue
        text = path.read_text(encoding="utf-8", errors="ignore")
        matches = sorted({next(value for value in match if value) for match in VERSION_PATTERN.findall(text)})
        if matches:
            rows.append({
                "file": path.relative_to(REPO_ROOT).as_posix(),
                "versions": "; ".join(matches),
            })
    return rows


environment_rows = collect_environment_versions(REPO_ROOT / "defense")
with (OUTPUT_DIR / "environment_versions.csv").open("w", encoding="utf-8", newline="") as handle:
    writer = csv.DictWriter(handle, fieldnames=["file", "versions"])
    writer.writeheader()
    writer.writerows(environment_rows)
environment_rows[:10]


# %% [markdown]
# ## 4. Ma trận bằng chứng reviewer

# %%
requirements = [
    ("Random removal baseline", "R1", "MISSING", "Cần train/eval đối chứng, số lần loại bỏ phải khớp curation thật."),
    ("Correction-only và removal-only", "R1, R2", "MISSING", "Cần tách rule sửa nhãn khỏi rule xóa ảnh/box."),
    ("Ít nhất 3 random seeds", "R1, R2", "PARTIAL", "Seed 42/36/85 có log; RT-DETR-R101 seed 36/85 chưa hoàn tất."),
    ("Low-cost curation baseline", "R1", "MISSING", "Cần chốt baseline heuristic không dùng model/reviewer."),
    ("Cách xác định ảnh synthetic", "R1", "AVAILABLE", "Rule D dùng prefix v65_syn và audit unseen foreign_object."),
    ("Số người review, tiêu chí, thời gian", "R1, R2", "PARTIAL", "Có decision log/tiêu chí; thiếu reviewer identity hoặc thời gian nếu CSV không ghi."),
    ("Inter-reviewer agreement", "R1", "MISSING", "Chỉ tính được khi cùng mẫu có ít nhất hai reviewer độc lập."),
    ("Thống kê sáu dataset nguồn", "R2, R3", "MISSING", "Cần manifest nguồn hoặc dataset gốc được mount."),
    ("Original-to-unified class mapping", "R2, R3", "PARTIAL", "Cần gom mapping rải rác thành một bảng chuẩn."),
    ("Source overlap và deduplication", "R2, R3", "AVAILABLE", "Có exact hash, dHash và leakage audit."),
    ("Độ chính xác annotation đã sửa", "R2", "PARTIAL", "Có log duyệt broken_strand; 215 insulator chưa duyệt từng box."),
    ("Độ tin cậy validation và test", "R2", "PARTIAL", "Có label/version audit; cần audit mẫu độc lập nếu reviewer yêu cầu."),
    ("Training convergence sau 50 epochs", "R1", "AVAILABLE", "Có results.csv/training curves, trừ một số run thiếu log."),
    ("PyTorch và CUDA version", "R1", "AVAILABLE", "Trích trực tiếp từ log bằng cell 3."),
    ("Source-specific generalization", "R3", "MISSING", "Cần source_id theo ảnh để đánh giá leave-one-source-out/per-source."),
]

with (OUTPUT_DIR / "reviewer_requirement_matrix.csv").open("w", encoding="utf-8", newline="") as handle:
    writer = csv.writer(handle)
    writer.writerow(["requirement", "reviewer", "status", "evidence_or_next_action"])
    writer.writerows(requirements)

requirements

