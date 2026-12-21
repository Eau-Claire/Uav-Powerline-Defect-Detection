# Hỏi đáp: chọn checkpoint và seed 36/85

**Chọn checkpoint thế nào?** Chỉ dùng validation, không dùng test. Seed 42: chọn trong các checkpoint Camber lưu mỗi 5 epoch
(YOLO theo val mAP50, RT-DETR theo val mAP50-95). Seed 36/85: YOLO theo val mAP50-95 (mặc định Ultralytics),
RT-DETR theo val loss thấp nhất. Raw và curated luôn dùng chung một quy tắc.

**Vậy có thiên vị curated không?** Không. Quy tắc cố định trước khi chấm test, áp dụng như nhau cho hai nhánh.
Checkpoint seed 42 được chốt ngày 02/11, trước khi tập test V5 tồn tại (03/11). Ở seed 42, checkpoint curated còn thấp
hơn hoặc bằng epoch tốt nhất (thiệt chứ không lợi). Kiểm tra epoch 45 cho YOLO26m: 82.24 so với 82.30 mAP50.
Trên Full V5 (3 seed), trung bình curated cao hơn raw ở cả 6 mô hình (mAP50 +0.8 đến +4.9 pp). Ngoại lệ duy nhất: YOLO11n ở seed 36 và 85, mAP50 thấp hơn 0.23 và 0.12 pp nhưng mAP50-95 vẫn cao hơn.

**Vì sao RT-DETR seed 36/85 khác seed 42?** Pipeline cũ gặp lỗi khi train lại (NaN, lỗi loss denoising của transformers cũ).
Đã chuyển sang transformers 5.20.2 và train lại từ đầu. R101 bị phân kỳ với AMP nên train FP32 với warmup 2000 bước;
R50 giữ nguyên AMP. Chỉ chấm các run đủ 50 epoch; run hỏng bị bỏ và không đưa vào bảng.

**Sao không so val giữa raw và curated?** Hai nhánh có tập val khác nhau (do curation sửa nhãn).
So sánh công bằng chỉ dựa trên cùng một tập test V5.

**Câu trả lời ngắn:** "Quy tắc chọn checkpoint là mặc định của từng framework, chỉ dựa trên validation, cố định trước
khi chấm test và giống nhau cho raw và curated. Kết luận curated tốt hơn đứng vững qua 3 seed."
