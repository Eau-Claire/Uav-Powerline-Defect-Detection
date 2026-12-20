# Ví dụ minh họa từng rule curation

Mỗi thư mục có 8 ảnh train chọn ngẫu nhiên (seed 42) trong `artifacts/curation_log/changes.csv`.

| Thư mục | Rule | Cách đọc |
|---|---|---|
| A_bird_nest_flip | A: box bird_nest bị lật ngang (182 box) | trái đỏ = raw, phải xanh = sau sửa (x' = 1 − x) |
| H_sam_tighten_insulator | H: SAM 2.1 siết box insulator | chỉ vẽ box được siết; đỏ = raw, xanh = SAM |
| C_person_as_foreign_object | C: người bị gán foreign_object / ảnh dán người | nhãn raw của ảnh/box bị loại |
| D_synthetic_foreign_object | D: ảnh foreign_object tổng hợp (239 ảnh) | nhãn raw của ảnh bị loại |
| E_quarantine | E: cách ly sau review (92 ảnh) | nhãn raw của ảnh bị loại |
| G_contact_sheet_review | G: box foreign_object bị loại sau review | nhãn raw |

Rule B và F không đổi gì trong bản build nên không có ví dụ.
Tạo lại: `python defense/10_curation_rule_examples/make_examples.py --n 8`
