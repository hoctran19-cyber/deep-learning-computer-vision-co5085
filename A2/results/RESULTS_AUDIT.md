# Kiểm toán kết quả A2

Tài liệu này ghi lại những kết luận được các hiện vật trong repository hỗ trợ. Không tạo lại hay thay đổi dataset, model, prediction, dòng history hoặc metric nào.

## Dataset và manifest E0

`e0_report.json` ghi nhận các kiểm tra ảnh/nhãn đã đạt: 18.000 ảnh train, 2.000 ảnh validation và 5.000 ảnh test; không có nhãn bị thiếu, nhãn mồ côi hoặc annotation không hợp lệ. Trường `all_valid` chỉ phản ánh kiểm tra tính toàn vẹn ảnh/nhãn; đối chiếu toàn bộ manifest với các file ảnh thực tế chưa hoàn tất.

So sánh tập đường dẫn trong báo cáo không tìm thấy đường dẫn nào khớp ở bất kỳ split nào (train 18.000/18.000, validation 2.000/2.000, test 5.000/5.000). Ví dụ cho thấy khác biệt về cách biểu diễn: đường dẫn train trong manifest bắt đầu bằng `ccpd_base/<stem>`, còn đường dẫn ảnh đã chuẩn bị chỉ là `<stem>`; đường dẫn test trong manifest bắt đầu bằng `ccpd_blur/<stem>`, còn ảnh đã chuẩn bị dùng `ccpd_blur__<stem>`. Notebook so sánh chuỗi đường dẫn tương đối sau khi bỏ một số tiền tố `images/<split>` hoặc `<split>` và phần mở rộng file; notebook không xử lý việc làm phẳng thư mục subset hoặc bí danh basename.

Notebook E0 đọc manifest có sẵn tại `/content/drive/MyDrive/ComputerVision/A2/CCPD_reduced/manifest.csv`, không tạo manifest đó. Manifest tải từ Drive có SHA-256 `fa55a6fc90a45f9c83b01dd6e057cc9e54c6e0c173307fff0367d4defb20a416`, gồm 25.000 dòng: 18.000 train, 2.000 validation, 5.000 test; cả `original_path` và `output_path` đều không trùng. Notebook nhận dạng tải dataset YOLO từ `yolo_detection.zip` trên Google Cloud Storage.

Với split test, lấy `subset` + `__` + tên file từ manifest cho đúng 5.000 tên duy nhất, khớp hoàn toàn tập tên ảnh trong CSV detector và tập tên crop trong cả ba CSV recognition: không thiếu hoặc thừa tên. Với train/validation, mới đối chiếu được 5 ví dụ mỗi split sau khi bỏ thư mục `ccpd_base/`. Chưa đối chiếu đầy đủ hai split này với inventory ảnh đã chuẩn bị, cũng chưa so sánh nội dung ảnh ở bất kỳ split nào. Các CSV là bằng chứng về tên mẫu được ghi trong kết quả, không thay thế kiểm tra trực tiếp hai cây dữ liệu và nhãn thực tế.

## Checkpoint detector E0

Checkpoint detector `best.pt` trong archive `outputs` tải từ Drive có kích thước 14.358.063 bytes và SHA-256 `303bd18d76382a54d4101e695be16e10a7c6a19912bc266f99036f12d46190ed`, khớp output notebook E0 và `e0_report.json`. Ba checkpoint nhận dạng trong cùng archive có metadata và hash sau (đọc metadata pickle bằng `pickletools`, không thực thi checkpoint):

| Recognizer | Best epoch | Validation exact | SHA-256 |
|---|---:|---:|---|
| CRNN | 30 | 0.9920 | `0c80cc891f8e24edaf5aba8ad0ec06f6fd0c08a803807155b11b03b033b5bfe2` |
| PDLPR-inspired | 34 | 0.9935 | `3b4e4fc46882348fa0113f5d0b9cc1273f747b79d20efebb6e2ded59dc835a6f` |
| PDLPR-inspired + MemQ | 39 | 0.9920 | `95cdc2fafc75430bd44d6f21891c6e938d73e5f276d1458fd7506e35a8eaadb0` |

Epoch phù hợp với output recognition đã lưu. Các CSV detector, ba CSV prediction recognition và CSV E2E trong archive đều trùng byte với bản tương ứng trong repository. Tuy nhiên, output E2E cũ không ghi hash checkpoint; sự hiện diện chung trong archive và đường dẫn notebook không chứng minh chắc chắn checkpoint nào đã được dùng cho run cũ.

## Số epoch E2 và lựa chọn lần chạy

Phần siêu tham số PDLPR trong notebook nhận dạng đặt `epochs=40`; biến toàn cục `EPOCHS=30` là giá trị mặc định cho CRNN. Output của cell huấn luyện được lưu trong notebook ghi cấu hình 40 epoch, đủ từng epoch từ 1 đến 40 cho cả hai biến thể E2 và không có thông báo resume (code sẽ in thông báo khi nạp `last.pt`). Bằng chứng này phù hợp với một lần chạy mới đủ 40 epoch, không phải chạy tiếp từ checkpoint. Hàm ghi kết quả test đã ghi nhầm giá trị toàn cục vào `epochs_cfg` cho mọi kiến trúc. Cả hai history E2 chính đều có epoch 1–40, vì vậy metadata cấu hình đã được sửa thành 40 và `epochs_run` cũng là 40. Checkpoint tốt nhất vẫn ở epoch 34 (`e2_pdlpr`) và 39 (`e2_pdlpr_memq`); theo logic chỉ lưu khi có cải thiện nghiêm ngặt của notebook, các epoch sau có validation bằng điểm không thay thế checkpoint được lưu trước đó.

Notebook hỗ trợ resume từ `last.pt`. Output nhúng trong notebook là bằng chứng cho kết luận lần chạy mới; metadata best checkpoint trong archive phù hợp với epoch đã ghi, nhưng chưa chứng minh độc lập lịch sử resume của run đó.

Kết quả chính nằm trong `results/`: history có 40 epoch và các CSV dự đoán E2 có 5.000 dòng với prediction không rỗng. Lần chạy E2 riêng trong `results_run1_plateau/` thất bại/không hội tụ: history có 9 epoch với `val_exact=0`, cả 5.000 prediction nhận dạng đều rỗng/sai và cả 5.000 prediction end-to-end đều rỗng. Các file này được giữ lại để kiểm toán; những file so sánh chính tiếp tục dùng dữ liệu trong `results/`.

## Protocol nhận dạng và end-to-end

CSV nhận dạng đánh giá 5.000 crop được cắt theo nhãn YOLO ground-truth, với margin 10%. Đếm lại điều kiện `pred == gt` cho kết quả 3.144/5.000 = 0.6288.

CSV end-to-end đánh giá toàn bộ 5.000 ảnh test sau khi detector E0 chạy (confidence 0.25, NMS IoU 0.45), chọn detection có confidence cao nhất rồi cắt theo box dự đoán với margin 10% tương tự. Metric này còn yêu cầu IoU > 0.6. Đếm lại điều kiện `(iou > 0.6) and (e2_pdlpr_pred == gt)` cho kết quả 3.254/5.000 = 0.6508. Độ chính xác nhận dạng có điều kiện IoU > 0.7 là metric khác (0.68416). Đây là các protocol hợp lệ nhưng khác nhau, không thể dùng thay thế cho nhau như cùng một giá trị accuracy nhận dạng.

Ba CSV recognition có tên mẫu cùng thứ tự với CSV detector ở cả 5.000 dòng. CSV end-to-end có `(subset, gt)` tương ứng với các CSV recognition và IoU tương ứng với CSV detector ở cả 5.000 dòng (chênh lệch lớn nhất khoảng 2,73 × 10⁻⁷). Đây là bằng chứng hỗ trợ phép đối chiếu theo thứ tự, không phải ID mẫu được lưu trực tiếp trong output E2E; một số cặp `(subset, gt)` bị lặp. Notebook hiện sẽ ghi `crop_rel` cho các output end-to-end trong tương lai. JSON end-to-end cũ không ghi epoch/hash checkpoint, vì vậy chưa xác minh được checkpoint đã dùng cho các metric hiện tại.

| Metric | Số mẫu | Điều kiện | Nguồn |
|---|---:|---|---|
| Recognition exact match | 5.000 | Crop theo nhãn ground-truth; khớp chính xác toàn bộ ký tự | `recognition/results/e2_pdlpr_test_preds.csv` (`pred`, `gt`) |
| End-to-end exact match có điều kiện detector | 5.000 | IoU của box dự đoán > 0.6 và khớp toàn bộ ký tự; mẫu số gồm mọi dòng test | `end_to_end/results/e2e_per_image.csv` (`iou`, `e2_pdlpr_pred`, `gt`) |
| Recognition exact match khi detection đúng | 4.401 mẫu đủ điều kiện | Khớp chính xác chuỗi ký tự với điều kiện IoU > 0.7 | `end_to_end/results/e2e_per_image.csv`; tổng hợp trong `end_to_end/results/e2e_e2_pdlpr.json` |

## Cần xác minh lại

1. Mount dataset CCPD gốc và dataset YOLO đã chuẩn bị trong Colab, ánh xạ từng `output_path` của cả ba split tới ảnh thực tế; kiểm tra tập file, nội dung ảnh và nhãn, rồi chạy lại E0 với quy tắc ánh xạ đã xác minh.
2. Để xác định độc lập history 40 epoch có resume hay không, cần thêm log/metadata gốc của lần chạy đó.
3. Các output cũ chưa lưu ID mẫu duy nhất hoặc hash/epoch checkpoint. Notebook hiện ghi `crop_rel`, epoch recognizer và SHA-256 của detector/recognizer khi chạy E2E lần sau; các trường mới không xác minh được hồi tố checkpoint của kết quả cũ. Muốn kiểm toán run cũ cần thêm log/metadata gốc; muốn tạo output mới có đầy đủ các trường cần có dataset và checkpoint để chạy inference.
