# Báo cáo Day 19 · Active learning

Giữ các đề mục và điền nội dung vào từng chỗ trống. Nếu chưa có dữ liệu, điền `N/A` và lý do. Giữ thông tin cá nhân ngoài báo cáo.

## 1. Dữ liệu

- **Weight khởi tạo:** `yolo26n.pt` (trọng số COCO). Cấu hình train: 50 epoch, `imgsz=640`, `batch=8`, `freeze=23`, `optimizer=AdamW`, `lr0=0.001`.
- **Số ảnh test và số box theo từng lớp:** 30 ảnh test (`labels/test.xml`), tổng 101 box: `car` 76, `truck` 10, `pedestrian` 15.
- **Cách tôi chọn 20 ảnh vòng 0 và lý do:** Chạy `al.py init --seed 42` để lấy 20 ảnh trải đều qua các đoạn ghi trong `data/pool/images/`, đảm bảo hai ảnh cùng đoạn ghi cách nhau tối thiểu 3 giây, giúp tập train khởi đầu đa dạng bối cảnh thay vì tập trung vào một đoạn video.
- **Quy ước tôi tự thêm khi gán nhãn:** Tuân thủ `docs/GUIDELINE.md` (ngưỡng cao ≥ 16 px, bỏ nắp capo và phản chiếu kính lái, rơ-moóc không gán). Không phát sinh quy ước ngoại lệ ngoài guideline.

## 2. Kết quả từng phase

| Model | Ảnh train | mAP50 | Precision | Recall | F1 | AP50 car | AP50 truck | AP50 pedestrian |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| baseline | 0 | 0.715 | 0.796 | 0.772 | 0.784 | 0.854 | 0.647 | 0.643 |
| round0 | 20 | 0.734 | 0.825 | 0.792 | 0.808 | 0.885 | 0.710 | 0.607 |
| round1 | 35 | 0.720 | 0.810 | 0.802 | 0.806 | 0.865 | 0.677 | 0.619 |
| round2 | 50 | 0.740 | 0.798 | 0.822 | 0.810 | 0.874 | 0.721 | 0.624 |

**AP50** đo chất lượng phát hiện của từng lớp ở ngưỡng [IoU](docs/GUIDELINE.md#2-cách-vẽ-box) 0,50. **mAP50** là trung bình AP50 của các lớp có nhãn trong bộ test. Dấu `–` nghĩa là chỉ số chưa xác định, chẳng hạn AP50 của một lớp không có nhãn test.

## 3. Từng vòng active learning

| Vòng | Số ảnh đã duyệt / số ảnh được chọn | Số box giữ / chỉnh / đổi lớp / thêm / xóa | ID ảnh bất định tiêu biểu và vì sao model phân vân |
|---|---:|---|---|
| round1 | 15 / 15 | 56 / 6 / 2 / 4 / 6 | `d19_238.jpg` (uncertainty 0.9011, 9 box): cảnh nhiều xe chồng lấn và có vật ở xa kích thước nhỏ khiến confidence của nhiều box dao động quanh 0.5. |
| round2 | 15 / 15 | 33 / 11 / 3 / 8 / 5 | `d19_119.jpg` (uncertainty 0.8118, 6 box): có nhiều vật thể nhỏ/bị che khuất một phần và dễ nhầm ranh giới giữa `car` và `truck`. |

## 4. Phân tích

- **So sánh model sau train với baseline COCO:** Từ `baseline` (0 ảnh) đến `round2` (50 ảnh), `mAP50` tăng từ `0.715` lên `0.740` (+0.025), `Recall` tăng đều qua từng vòng (`0.772 → 0.792 → 0.802 → 0.822`), `F1` tăng từ `0.784` lên `0.810`. Riêng ở `round1`, `mAP50` giảm nhẹ (`0.734 → 0.720`) do FP của `car` tăng (10 → 13) trước khi phục hồi ở `round2` (`0.740`).
- **Lớp nào cải thiện nhiều nhất, lớp nào kém nhất và vì sao?**
  - Cải thiện nhiều nhất: `truck` (`0.647 → 0.721`, +0.074 AP50), nhờ bổ sung thêm mẫu `truck` đặc thù của bộ dữ liệu (10 box ở `round1`, 10 box ở `round2`) giúp model học đúng ranh giới `truck` theo guideline (không gán rơ-moóc/buýt).
  - Kém nhất: `pedestrian` (`0.643 → 0.624`, -0.019 AP50, recall 0.467 ở `round2`), do số lượng mẫu `pedestrian` trong tập train rất ít (chỉ 13 box tổng cộng qua 3 vòng: 5 + 3 + 5) và người đi bộ trong ảnh thường nhỏ, sát ngưỡng 16 px hoặc đứng sát nhau.
- **Lỗi theo ID ảnh (round2):**
  - **Bỏ sót (FN):** `d19_024.jpg` bỏ sót 2 `pedestrian` nhỏ ở mép trái ảnh (`[6, 153, 16, 175]` và `[34, 153, 39, 170]`). *Giả thuyết:* kích thước box rất hẹp/nhỏ sát ngưỡng 16–22 px và thiếu dữ liệu `pedestrian` trong tập train khiến model bỏ qua ở ngưỡng tin cậy đánh giá.
  - **Nhận nhầm (FP):** `d19_253.jpg` nhận nhầm một `truck` (`[172, 154, 227, 194]`) thành `car` với độ tin cậy `0.9073` (đồng thời tính là FN của `truck`). *Giả thuyết:* góc nhìn chéo/kích thước trung bình làm hình dáng xe tải gần giống SUV/pickup lớn, cộng với mất cân bằng mẫu giữa `car` (127 box train) và `truck` (28 box train).
- **Ảnh model chọn khác gì so với ảnh tôi tự chọn ở vòng 0?**
  - Vòng 0 chọn ngẫu nhiên theo seed (trải đều các đoạn ghi), gồm nhiều ảnh đường thoáng, ít vật thể (trung bình 2.25 box/ảnh: 45 box trên 20 ảnh).
  - Vòng 1 và 2 do active learning chọn theo độ bất định cao nhất lại tập trung vào các khung hình đông xe, nhiều xe chồng lấn hoặc ở xa (trung bình 4.53 box/ảnh ở `round1` và 3.67 box/ảnh ở `round2`), dẫn đến số box phải thêm/chỉnh/xóa nhiều hơn rõ rệt.

## 5. Giới hạn

- **Bộ test 30 ảnh từ ba đoạn ghi giới hạn cách tôi diễn giải kết quả như thế nào?**
  - Kích thước test nhỏ (30 ảnh, đặc biệt `truck` chỉ có 10 box và `pedestrian` chỉ có 15 box): chỉ cần thay đổi 1–2 dự đoán đúng/sai đã làm AP50 của `truck` hoặc `pedestrian` nhảy 5–10%, nên biến động nhỏ giữa các vòng (như `round0 → round1`) chưa đủ để kết luận chắc chắn về mặt thống kê.
  - Dữ liệu đến từ cùng phân phối 3 đoạn ghi camera hành trình ban ngày, chưa phản ánh khả năng tổng quát hóa sang điều kiện ban đêm, mưa hoặc góc camera khác.
- **Tôi dừng ở vòng nào, vì sao và sẽ làm gì nếu có thêm hai giờ?**
  - Dừng ở `round2` (tổng 50 ảnh train) theo mốc bài lab quy định (đủ 2 vòng active learning sau `round0`).
  - Nếu có thêm 2 giờ: (1) chạy tiếp `round3` và ưu tiên bổ sung thêm các khung hình có `pedestrian` để khắc phục mất cân bằng lớp; (2) rà lại toàn bộ FP giữa `car` và `truck` trên tập train để giảm nhầm lẫn hai lớp này; (3) thử nghiệm tinh chỉnh ngưỡng confidence / unfreeze thêm layer (thay vì `freeze=23`) khi số ảnh train đã đủ lớn.

## 6. Khai báo sử dụng AI

- **Phần tự thực hiện:** Trực tiếp gán nhãn từ đầu toàn bộ 30 ảnh `test` và 20 ảnh `round0`; tự soát, chỉnh sửa và duyệt toàn bộ pre-label cho 15 ảnh `round1` và 15 ảnh `round2` trên trình duyệt theo `docs/GUIDELINE.md`; trực tiếp chạy huấn luyện các vòng trên Google Colab.
- **Phần có hỗ trợ của AI:** Sử dụng trợ lý AI để hướng dẫn quy trình theo checkpoint, chạy các lệnh CLI (`tools/al.py`, `git`), trích xuất/đối chiếu số liệu từ `metrics.json`, `scores.csv`, `test_predictions.csv` và biên tập trình bày báo cáo. Toàn bộ số liệu trong báo cáo được giữ nguyên từ đầu ra của công cụ chấm.
