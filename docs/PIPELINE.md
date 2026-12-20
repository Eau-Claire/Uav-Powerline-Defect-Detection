# Pipeline curation dữ liệu train (bản build cuối)

Tài liệu này mô tả đúng pipeline đã tạo ra dataset train cuối (Finding Nemo) dùng trong
`paper_draft/SET490_Transmission_line_defect/final_main.tex`. Số liệu lấy từ log và manifest của bản
build, không lấy từ giá trị mặc định trong code.

## 1. Tổng quan

```
① Tạo bằng chứng (chạy trước, mỗi bước ra một file)
   scripts/label_audit_predict.py  → dự đoán model audit YOLO11n    → dùng cho B, D, E, F
   scripts/label_audit_flip.py     → danh sách ảnh bị lật           → dùng cho A
   data/label_audit/coco_person/run.py → phát hiện người (COCO)     → dùng cho C
   SAM 2.1 chạy hàng loạt          → data/label_audit/sam_tighten/sam_boxes.csv → dùng cho H
   scripts/label_audit_sheets.py   → contact sheet → người duyệt
                                     → data/label_audit/review_decisions.csv    → dùng cho G, E
        ↓
② Build 8 rule: scripts/label_audit_build.py
   → data/working/curated_combined/  (+ changes.csv, manifest.json)
        ↓
③ Cross-labelling có người duyệt: tools/roboflow_relabel/
        ↓
④ Dataset train cuối: finding_nemo_human_reviewed_6cls
```

## 2. Thứ tự rule trong bước build

Mỗi ảnh đi qua **một vòng lặp duy nhất** (`scripts/label_audit_build.py`, dòng 131–200).
Module I–IV trong paper là cách nhóm theo ý nghĩa; thứ tự chạy thật như sau.

### Ảnh train

```
G → C → D → E → A → C → F → B → G → H
```

| # | Rule | Việc làm | Dòng |
|---|---|---|---|
| 1 | G | Người duyệt chốt bỏ ảnh → bỏ cả ảnh; bỏ box đã đánh dấu (tọa độ gốc) | 137–143 |
| 2 | C | Ảnh tổng hợp dán người (`_syn_person_`) → bỏ cả ảnh | 145 |
| 3 | D | Ảnh tổng hợp (`v65_syn`) mà model audit không bao giờ fit được vật thể dán → bỏ cả ảnh | 148 |
| 4 | E | Ảnh thật có broken_strand/foreign_object model không thấy, người duyệt chốt `quarantine` → bỏ cả ảnh | 151 |
| 5 | A | Lật tọa độ x nếu ảnh bị phát hiện ngược | 156 |
| 6 | C | Bỏ box foreign_object trùng người (conf ≥ 0.6, IoU ≥ 0.5) | 159–167 |
| 7 | F | Bỏ box có cạnh < 4 px | 170 |
| 8 | B | Thêm bird_nest (conf ≥ 0.6, IoU < 0.3 với nhãn sẵn có) | 175–183 |
| 9 | G | Bỏ/thêm box theo người duyệt (tọa độ sau khi lật) | 185–191 |
| 10 | H | Thay box insulator bằng box SAM | 192–200 |

Bước 1–4 lọc cả ảnh: ảnh bị loại thì dừng, không chạy bước sau. Bước 5–10 sửa từng box.

Điều kiện Rule H (dòng 97–103): box SAM phải nằm trong box gốc (cho lệch 2% mỗi cạnh, tức chỉ co
vào), `0.50 ≤ IoU < 0.85`, và **chỉ áp cho insulator** (`class6 == 0`). bird_nest và foreign_object bị
loại có chủ đích: SAM cắt mất cành ở mép tổ chim và dây/đuôi của vật thể lạ, làm box lẫn quy ước.

### Ảnh val_clean

```
G → A → C → G → H
```

Chỉ áp các sửa khách quan. D, E, F, B và bước bỏ ảnh của C chỉ chạy cho train. `val` gốc giữ nguyên.

### Vì sao thứ tự này

- Lọc ảnh trước, sửa box sau: không tốn công sửa ảnh sắp bị bỏ.
- A trước H: H khớp box theo tọa độ tâm, và box SAM được tính trên nhãn đã sửa lật.
- F trước B: bỏ box rác trước rồi mới tính IoU để quyết định thêm bird_nest.
- H cuối cùng: làm khít box khi tập box đã chốt.

## 3. Bằng chứng của bản build cuối

`data/working/curated_combined/manifest.json` (bản sao log ở `artifacts/curation_log/changes.csv`):

- chạy lúc `2026-10-20T16:51:35Z`
- tham số: `nest_conf 0.6`, `person_conf 0.6`, `keep_insulator true`,
  `review = data/label_audit/review_decisions.csv`, `tighten = data/label_audit/sam_tighten/sam_boxes.csv`
- SHA-256 dataset đầu vào và nhãn đầu ra
- `val_policy`: `val` giữ nguyên; `val_clean = A_hflip + C_person + G_review + H_tighten`

Thay đổi thực tế trên train (khớp bảng `tab:rules` của paper):

| Rule | Kết quả |
|---|---|
| A | 182 box lật lại |
| B | 0 thay đổi |
| C | 100 ảnh bỏ (619 box) + 125 box foreign_object bỏ trên ảnh giữ lại |
| D | 239 ảnh bỏ (1,687 box) |
| E | 92 ảnh bỏ (108 box) |
| F | 0 thay đổi |
| G | 64 box bỏ |
| H | 1,141 box insulator làm khít (thêm 126 box trên `val_clean`) |

Kiểm lại số Rule H trực tiếp từ log:

```bash
python3 -c "import csv,re;r=[x for x in csv.DictReader(open('artifacts/curation_log/changes.csv')) if x['rule']=='H_tighten' and x['split']=='train'];print(sum(int(re.findall(r'\d+',x['detail'])[0]) for x in r))"
# 1141
```

## 4. Cross-labelling (sau 8 rule)

`tools/roboflow_relabel/`, xem `HANDOFF.md` mục "Human-reviewed final TRAIN labels (2026-10-31)".

- Đề xuất từ YOLO teacher và Roboflow, confidence ≥ 0.6.
- Trùng box cùng lớp với IoU ≥ 0.3: bỏ qua (đã có nhãn).
- Trùng box khác lớp với IoU ≥ 0.5: vào hàng conflict review.
- Mọi ứng viên qua người duyệt; `apply_human_review.py` chỉ thêm box `accept`.
- `assemble_finding_nemo_dataset.py` dừng nếu split nào chưa ở trạng thái `human_review_applied`.

Kết quả train: 2,865 đề xuất → 2,607 accept, 231 reject, 11 unsure, 16 chưa duyệt.

## 5. Tập test V5 (nhánh riêng, không qua pipeline trên)

`benchmakring_transmission_line_defect_model/data/test_main_v5_full_consensus_assisted/freeze.json`:
215 box insulator thêm tự động khi 4/4 model YOLO curated cùng đề xuất với confidence trung bình ≥ 0.50,
không có người duyệt từng box. Tham số thật nằm trong `freeze.json`; giá trị mặc định trong
`build_insulator_consensus_proposals.py` (3 model, conf 0.20) **không** phải tham số đã chạy.

## 6. Lưu ý: file cũ, không thuộc bản build cuối

| File | Lý do |
|---|---|
| `scripts/build_v7.py`, `scripts/audit_v6_boxes.py` | Pipeline đời v6/v7, quy tắc khác |
| `scripts/sam_tighten.py` | Thí nghiệm quy ước "v8" làm sau (cộng margin vào box); **không** tạo ra `sam_boxes.csv` |
| `data/label_audit/README.md`, mục v3 | Ghi 1,594 box SAM (gồm 453 foreign_object) và 148 box `val_clean`: số trước khi loại foreign_object khỏi Rule H |
| `legacy/`, `revision_audit/` | Bản build và số liệu lịch sử |

Bước chạy SAM hàng loạt tạo ra `sam_boxes.csv` không có script trong repo; lời gọi SAM nằm trong notebook
kiểm `legacy/notebooks/v6p5/v6p5-17a_20261012-sam-tighten-check.ipynb`.
