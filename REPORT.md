# Báo cáo Day 19 · Active learning

Giữ các đề mục và điền nội dung vào từng chỗ trống. Nếu chưa có dữ liệu, điền `N/A` và lý do. Giữ thông tin cá nhân ngoài báo cáo.

## 1. Dữ liệu

- **Weight khởi tạo**: `yolo26n.pt` (trọng số COCO), dùng chung cho baseline và các vòng round0, round1, round2.
- **Số ảnh test và số box theo từng lớp** (`car`, `truck`, `pedestrian`): 30 ảnh từ ba đoạn ghi R04, R05, R06, gồm 81 `car`, 11 `truck`, 10 `pedestrian`.
- **Cách tôi chọn 20 ảnh vòng 0 và lý do**: Tôi giữ danh sách do `al.py init --seed 42` gợi ý. Danh sách này đã trải đều 7 đoạn ghi, mỗi đoạn 2–3 ảnh, và có đủ ba lớp (33 `car`, 5 `truck`, 5 `pedestrian`). Seed cố định giúp người khác chạy lại vẫn ra đúng bộ ảnh này. Nếu tự chọn, tôi dễ nghiêng về những ảnh "đẹp" và làm tập train ban đầu bị lệch.
- **Quy ước tôi tự thêm khi gán nhãn** (kèm ID ảnh nếu có): Pickup thùng thấp gán `car` dù COCO gọi là truck (d19_037, d19_184, d19_220). Khung lưới nhìn từ phía sau coi là rơ-moóc nên không gán (d19_007, d19_047, d19_191, d19_230). Xe nhà di động (RV) gán `truck` (d19_272). Xe công trình gắn bảng đèn mũi tên cao hơn cabin gán `truck` (d19_137). Box thấp hơn 16 px thì bỏ, kể cả khi chỉ thiếu 1 px (d19_068, d19_266).

## 2. Kết quả từng phase

Dán bảng từ `results/summary.md` sau khi chạy `python3 tools/al.py summary`.

**AP50** đo chất lượng phát hiện của từng lớp ở ngưỡng [IoU](docs/GUIDELINE.md#2-cách-vẽ-box) 0,50. **mAP50** là trung bình AP50 của các lớp có nhãn trong bộ test. Dấu `–` nghĩa là chỉ số chưa xác định, chẳng hạn AP50 của một lớp không có nhãn test.

| Model | Ảnh train | mAP50 | Precision | Recall | F1 | AP50 car | AP50 truck | AP50 pedestrian |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| baseline | 0 | 0.705 | 0.816 | 0.784 | 0.800 | 0.880 | 0.363 | 0.873 |
| round0 | 20 | 0.754 | 0.892 | 0.814 | 0.851 | 0.928 | 0.542 | 0.792 |
| round1 | 35 | 0.791 | 0.887 | 0.843 | 0.864 | 0.933 | 0.597 | 0.842 |
| round2 | 50 | 0.784 | 0.859 | 0.833 | 0.846 | 0.907 | 0.653 | 0.790 |

## 3. Từng vòng active learning

Dùng số ảnh trong `selections/roundN.txt` làm mẫu số. Lấy số box từ `labels/roundN.edits.json`. Nếu còn ảnh chưa duyệt, ghi lý do.

| Vòng | Số ảnh đã duyệt / số ảnh được chọn | Số box giữ / chỉnh / đổi lớp / thêm / xóa | ID ảnh bất định tiêu biểu và vì sao model phân vân |
|---|---:|---|---|
| round1 | 15 / 15 | 39 / 21 / 0 / 1 / 9 | d19_025 (0,93): có khung lưới lớn và nhiều xe đỗ chồng nhau, model không tách được đâu là một xe riêng, đâu là phần của khung nên sinh nhiều box chồng nhau với độ tin cậy lưng chừng. |
| round2 | 15 / 15 | 39 / 3 / 0 / 1 / 3 | d19_093 (0,68): xe ở mép trái bị cắt mất một phần, model không đủ thông tin để phân biệt `car` hay `truck` nên gán cả hai lớp cho cùng một xe. |

Nếu đã hoàn thành vòng 3, thêm một dòng vào bảng.

## 4. Phân tích

- **So sánh model sau train với baseline COCO** (dùng AP50 theo từng lớp nếu có): mAP50 tăng từ 0,705 (baseline) lên 0,784 ở round2, cao nhất 0,791 ở round1. AP50 `car` tăng từ 0,880 lên 0,907, `truck` tăng từ 0,363 lên 0,653. Riêng `pedestrian` giảm từ 0,873 xuống 0,790.
- Lớp nào cải thiện nhiều nhất, lớp nào kém nhất và vì sao? `truck` cải thiện nhiều nhất. Baseline COCO gọi pickup là truck, nên trên test có nhiều truck "ảo" với độ tin cậy 0,68–0,89 (d19_037, d19_084, d19_184, d19_220), kéo precision của `truck` xuống. Sau khi fine-tune với quy ước pickup gán `car`, round2 đã sửa hết các ca này. Test chỉ có 11 truck nên sửa vài box là AP đã đổi rõ. `pedestrian` kém và dao động nhất (0,87 → 0,79 → 0,84 → 0,79): test chỉ có 10 người, mỗi người chiếm khoảng 10% recall, và dữ liệu train cũng ít người (5 + 2 + 6 box). Tôi xem đây là nhiễu do mẫu nhỏ hơn là một xu hướng thật.
- **Lỗi theo ID ảnh** (một ví dụ bỏ sót và một ví dụ nhận nhầm nếu có, kèm giả thuyết cho từng lỗi): Bỏ sót ở d19_123: xe `car` ở xa (x≈229–251) chỉ cao khoảng 16 px, sát ngưỡng gán nhãn. Giả thuyết là vật quá nhỏ và tập train có ít xe cỡ này nên độ tin cậy không vượt 0,25. Nhận nhầm ở d19_253: model báo `pedestrian` với conf 0,70 ở mép phải (x≈440–466), nơi nhãn test không có người. Giả thuyết là một vật dáng đứng trên nền tối bị nhầm thành người, vì dữ liệu train có quá ít ví dụ người. Một box sai có độ tin cậy cao như vậy làm tụt precision ngay đầu đường PR.
- Ảnh model chọn khác gì so với ảnh tôi tự chọn ở vòng 0? Vòng 0 lấy đều theo đoạn ghi, trung bình khoảng 2 box/ảnh. Ảnh model chọn ở vòng 1 đông hơn (khoảng 4 box/ảnh), có nhiều xe đỗ chồng nhau và khung lưới, đúng là những cảnh model đang yếu. Vòng 2 có ít xe hơn nhưng nhiều người hơn (6 `pedestrian`) và có các ca mơ hồ giữa `car` và `truck` ở mép ảnh.

Tìm dự đoán theo ID trong `results/roundN/test_predictions.csv`. Trong `preview.jpg`, box xanh là nhãn test và box đỏ là dự đoán. CSV và preview chỉ hiện dự đoán có độ tin cậy từ 0,25. AP50 còn tính dự đoán dưới ngưỡng này.

Nếu `fn = 0` (bỏ sót) hoặc `fp = 0` (nhận nhầm) trong `metrics.json`, ghi `N/A` cho loại lỗi tương ứng, ví dụ `N/A (FP = 0)`.

## 5. Giới hạn

- Bộ test 30 ảnh từ ba đoạn ghi giới hạn cách tôi diễn giải kết quả như thế nào? Tôi tin vào xu hướng lớn: fine-tune tốt hơn baseline rõ rệt, và `truck` tăng nhờ sửa lỗi pickup. Tôi không tin vào các chênh lệch nhỏ dưới khoảng 0,02, như round2 thấp hơn round1 (0,784 so với 0,791), hay dao động của `pedestrian` và `truck`, vì mỗi lớp chỉ có 10–11 box và test chỉ đến từ ba đoạn ghi. Ngưỡng 16 px cũng tạo lỗi giả: round2 bắt được xe thật cao khoảng 15 px ở d19_068 và d19_266, nhưng các xe này không có nhãn test nên bị tính là nhận nhầm.
- Tôi dừng ở vòng nào, vì sao và sẽ làm gì nếu có thêm hai giờ? Tôi dừng ở vòng 2 vì mAP đã chững lại, còn số box phải sửa giảm từ 30 xuống 6. Nếu có thêm hai giờ, tôi sẽ thêm ảnh có `truck` và `pedestrian` vì đây là hai lớp ít mẫu nhất, rồi làm vòng 3 với các ảnh model đã chọn (như d19_110, d19_080). Ở lần làm sau, tôi sẽ chốt quy ước cho ca sát ngưỡng 16 px và khung lưới trước khi gán bộ test.
