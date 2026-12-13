# Tiến độ và bàn giao role B

Cập nhật theo file/output hiện có; không thay thế xác nhận tái chạy toàn pipeline.

| Đầu mục | Bằng chứng | Trạng thái |
|---|---|---|
| EDA ToN-IoT | 01 và bảng/hình toniot | Có kết quả |
| Review preprocessing, unit test | tests/test_common.py; người dùng xác nhận 6/6 pass | Đã kiểm tra |
| Adaptive sampling ToN-IoT | 02, train/val/test và sampling plan | Có kết quả; người dùng kiểm tra schema/NaN/inf |
| Tomek + SMOTE | 03b, seed_stability_v2 | Có kết quả âm: macro-F1 gốc 0,8763, Tomek+SMOTE 0,8727 |
| Kiểm tra feature selection BoT-IoT | Chưa thấy bảng top-K riêng | Còn thiếu; cần thống nhất với A mục tiêu so sánh, cách chọn K và pipeline BoT-IoT |
| Optuna UNSW | 04b, 50 trials, model, CV | Có kết quả; model được người dùng xác nhận chạy đúng validation |
| SHAP global | 05, global ranking và hình | Có kết quả |
| Alert LR | 07, config/model/bảng val và test | Có kết quả; OR chưa cho thấy lợi ích phát hiện bổ sung |
| Drift KS + SHAP | 09, 09b, output chính và confirmation | Có kết quả mô phỏng, đã ghi giới hạn; cell hậu kiểm batch 1 mới thêm chưa chạy |
| Review robustness của A | 06 và trao đổi review | Cần A chốt: khác biệt clean artifact và tên SHAP-guided perturbation so với FGSM |
| Review DP của A | 08 và trao đổi review | Cần A phối hợp: baseline LR cùng cấu hình/ngưỡng, phạm vi DP, môi trường tái lập |
| Cross-dataset UNSW → ToN-IoT | 10 | Chưa làm; tùy chọn, chờ xác nhận chuyển giai đoạn |
| Tích hợp và báo cáo | README còn thiếu bảng tổng kết | Chưa hoàn tất; chờ xác nhận chuyển giai đoạn |

## Giai đoạn đang chốt: Drift

- 09b đã có 30 batch calibration, 1.000 mẫu SHAP/batch và 6 cặp batch stress +0,15.
- Đã có bổ sung 6 batch validation mới với shift 0/0,01/0,03/0,05, giữ nguyên ngưỡng.
- KS phát hiện mọi batch bị can thiệp; phương sai SHAP bỏ sót nhiều trường hợp suy giảm metric.
- Shift +0,01 vẫn có max KS xấp xỉ 0,93: không gọi là drift nhẹ về phân phối.
- OR không có lợi ích phát hiện bổ sung trong các kịch bản hiện có.
- Phần drift không bị chặn bởi A. Người dùng tự chạy cell hậu kiểm batch 1 cuối 09b và lưu output nếu cần hoàn chỉnh phần hậu kiểm.
- Không đổi ngưỡng theo validation; không dùng test hay tự retrain.

## Các điểm cần phối hợp A (chưa gửi tin nhắn thay người dùng)

1. Chạy cùng hash/version và clean validation để chốt một bộ artifact chung. Không train lại chỉ để khớp số.
2. Robustness: phương pháp hiện tại thử +/- epsilon theo từng feature, chưa phải gradient FGSM. Chốt tên/phạm vi tuyên bố hoặc thống nhất triển khai bổ sung.
3. DP: dùng baseline LR thường cùng thiết lập và ngưỡng, ghi rõ DP cho bước nào; không suy ra toàn pipeline là DP. Tách môi trường DP khỏi môi trường model.
4. Feature selection BoT-IoT: A xác nhận có cần B chạy RF+SHAP riêng hay kiểm tra top-K UNSW trên BoT-IoT; hai câu hỏi khác nhau. Kế hoạch hiện yêu cầu kiểm tra tính ổn định giữa dataset.
5. Khi tích hợp: B phụ trách giải thích/drift, hỗ trợ review privacy; báo cáo B viết Data+Model+robustness theo phân công. Chưa bắt đầu giai đoạn này khi chưa được người dùng xác nhận.

## Thứ tự tiếp theo cần người dùng xác nhận

1. Chốt hậu kiểm batch 1 của drift (cùng giai đoạn hiện tại).
2. Xác nhận chuyển sang bù đầu mục feature selection BoT-IoT còn thiếu.
3. Review phối hợp A, sau đó xin xác nhận bước tích hợp/báo cáo.
4. Cross-dataset là tùy chọn, xác nhận riêng trước khi triển khai.

Không tự chạy pipeline, cài thư viện, git commit/push hoặc nhắn A. Mỗi bước chạy thí nghiệm sẽ do người dùng thực hiện.
