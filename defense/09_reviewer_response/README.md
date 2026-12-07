# Reviewer response evidence

Thư mục này dành cho bằng chứng và kết quả bổ sung theo yêu cầu R1-R3.

- Chạy `legacy/notebooks/defense_1_1/reviewer_evidence_audit.py` như notebook Jupytext (`# %%`) hoặc Python script.
- Script chỉ đọc dataset/log thật đang có và ghi các bảng kiểm kê vào thư mục này.
- Giá trị thiếu được ghi `MISSING`; không suy đoán hoặc tạo số liệu giả.
- Random-removal, correction-only/removal-only và low-cost baseline chỉ được báo cáo sau khi protocol được chốt và train/eval thật.
- Inter-reviewer agreement chỉ được tính khi cùng một mẫu có quyết định độc lập của ít nhất hai reviewer.

Các đầu ra dự kiến:

- `dataset_inventory.json`: số ảnh, box và phân bố class của các dataset đang mount.
- `review_evidence.json`: trường reviewer/annotator và khả năng tính agreement.
- `environment_versions.csv`: phiên bản PyTorch/CUDA trích từ log.
- `reviewer_requirement_matrix.csv`: trạng thái bằng chứng cho từng yêu cầu reviewer.
