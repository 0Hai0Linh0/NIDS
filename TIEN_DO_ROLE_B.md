# Tiến độ và bàn giao role B

Cập nhật theo file/output hiện có; không thay thế xác nhận tái chạy toàn pipeline.

| Đầu mục | Bằng chứng | Trạng thái |
|---|---|---|
| EDA ToN-IoT | 01 và bảng/hình toniot | Có kết quả |
| Review preprocessing, unit test | tests/test_common.py; người dùng xác nhận 6/6 pass | Đã kiểm tra |
| Adaptive sampling ToN-IoT | 02, train/val/test và sampling plan | Có kết quả; người dùng kiểm tra schema/NaN/inf |
| Tomek + SMOTE | 03b, seed_stability_v2 | Có kết quả âm: macro-F1 gốc 0,8763, Tomek+SMOTE 0,8727 |
| Kiểm tra feature selection BoT-IoT | [Notebook 03c](notebooks/03c_feature_selection_botiot.ipynb) | Đã đối chiếu ba bảng và chốt K = 20 theo Macro-F1 trung bình |
| Optuna UNSW | 04b, 50 trials, model, CV | Có kết quả; model được người dùng xác nhận chạy đúng validation |
| SHAP global | 05, global ranking và hình | Có kết quả |
| Alert LR | 07, config/model/bảng val và test | Có kết quả; OR chưa cho thấy lợi ích phát hiện bổ sung |
| Drift KS + SHAP | 09, 09b, output chính và confirmation | Có kết quả mô phỏng, đã ghi giới hạn; đã hậu kiểm batch 1, giữ nguyên ngưỡng |
| Review robustness của A | [Notebook 06](notebooks/06_adversarial_fgsm.ipynb) và [bảng tổng hợp](outputs/tables/unsw_shap_guided_robustness_overall.csv) | Đã chạy lại với model 04b (ce5f6e2b) và đối chiếu kết quả validation |
| Review DP của A | 08 và [bảng DP](outputs/tables/unsw_dp_lr_utility.csv) | Đã có baseline LR thường cùng cấu hình và ngưỡng 0,5. Còn cần A xác nhận phạm vi DP (chỉ bước huấn luyện LR 5 đặc trưng), môi trường tái lập và chạy nhiều hạt giống |
| Cross-dataset UNSW → BoT-IoT và ToN-IoT | [Notebook 10](notebooks/10_cross_dataset_eval.ipynb) và [bảng tổng hợp](outputs/tables/unsw_cross_dataset_binary_comparison.csv) | Đã chạy lại từ đầu với model 04b (ce5f6e2b) và đối chiếu kết quả |
| Tích hợp và báo cáo | README đã có bảng tổng hợp (trừ dòng LightGBM 48 đặc trưng chưa chạy); báo cáo role B ở `bao-cao-role-b/main.pdf` | Báo cáo role B đã biên dịch. Chưa xong: chạy lại pipeline end-to-end và thống nhất một file model với A; chờ xác nhận chuyển giai đoạn |

## Giai đoạn đang chốt: Drift

- 09b đã có 30 batch calibration, 1.000 mẫu SHAP/batch và 6 cặp batch stress +0,15.
- Đã có bổ sung 6 batch validation mới với shift 0/0,01/0,03/0,05, giữ nguyên ngưỡng.
- KS phát hiện mọi batch bị can thiệp; phương sai SHAP bỏ sót nhiều trường hợp suy giảm metric.
- Shift +0,01 vẫn có max KS xấp xỉ 0,93: không gọi là drift nhẹ về phân phối.
- OR không có lợi ích phát hiện bổ sung trong các kịch bản hiện có.
- Phần drift không bị chặn bởi A. Cell hậu kiểm batch 1 đã có output và nhận xét trong 09b.
- Không đổi ngưỡng theo validation; không dùng test hay tự retrain.

## Kết quả feature selection BoT-IoT

Notebook 03c dùng Random Forest và TreeSHAP để xếp hạng 48 đặc trưng trên 20% dữ liệu BoT-IoT, với SHAP tính trên 3.000 mẫu phân tầng. Trên 80% dữ liệu còn lại, notebook so sánh bốn giá trị K bằng CV phân tầng 5 fold. Bộ tiền xử lý được fit trên phần huấn luyện của từng fold. [Bảng xếp hạng SHAP](outputs/tables/botiot_shap_feature_ranking.csv)

| K | Macro-F1 CV (trung bình ± SD) | F1 Theft trung bình | Số đặc trưng trùng top-K UNSW |
|---:|---:|---:|---:|
| 5 | 0,8393 ± 0,0411 | 0,6275 | 0/5 |
| 10 | 0,9170 ± 0,0032 | 0,9607 | 1/10 |
| 15 | 0,9179 ± 0,0038 | 0,9728 | 4/15 |
| 20 | 0,9206 ± 0,0030 | 0,9688 | 9/20 |

**Chốt K = 20 cho thí nghiệm 03c** vì cấu hình này có Macro-F1 trung bình cao nhất trong bốn cấu hình đã thử. K = 15 có F1 Theft cao nhất và Macro-F1 thấp hơn K = 20 khoảng 0,0028. Các số liệu dùng để chọn K trong CV, còn hiệu năng trên tập test độc lập chưa được đánh giá. [Bảng top-K CV](outputs/tables/botiot_topk_cv_results.csv)

Hai danh sách top 20 trùng 9/20 đặc trưng. Đây là mức trùng của hai bảng xếp hạng theo giao thức hiện có. Hiệu năng khi dùng trực tiếp top-K của UNSW trên BoT-IoT là một câu hỏi thực nghiệm riêng. [Bảng overlap với UNSW](outputs/tables/botiot_unsw_topk_overlap.csv)

## Kết quả robustness với model 04b

Notebook 06 đánh giá SHAP-guided perturbation trên 120.070 mẫu UNSW validation bằng artifact LightGBM Optuna của notebook 04b (`unsw_lgbm_optuna.joblib`, SHA-256 bắt đầu bằng `ce5f6e2b`), cùng artifact với notebook 10. Lần chạy dùng lại danh sách 5 đặc trưng SHAP từ notebook 05.

| ε | Accuracy | Macro-F1 |
|---:|---:|---:|
| 0 | 98,21% | 0,6554 |
| 0,01 | 93,79% | 0,1213 |
| 0,05 | 93,77% | 0,1175 |
| 0,10 | 93,77% | 0,1162 |

Ở ε = 0,01, Macro-F1 giảm 0,5341 và F1 bằng 0 ở các lớp Analysis, Fuzzers, Reconnaissance và Worms; Backdoor, DoS và Shellcode còn không quá 0,011. Lớp Benign chiếm 93,43% tập validation. [Kết quả theo lớp](outputs/tables/unsw_shap_guided_robustness_per_class.csv)

## Kết quả đánh giá chéo với model 04b

Notebook 10 dùng LightGBM Optuna của notebook 04b (`unsw_lgbm_optuna.joblib`, SHA-256 bắt đầu bằng `ce5f6e2b`) và bộ tiền xử lý UNSW. Điểm Attack bằng 1 trừ xác suất lớp Benign, với ngưỡng phân loại 0,5 cho cả hai bộ dữ liệu.

| Tập đánh giá | Số mẫu | Tỷ lệ Attack | Accuracy | Precision | Recall | F1 | AP |
|---|---:|---:|---:|---:|---:|---:|---:|
| BoT-IoT | 1.568.212 | 98,31% | 16,28% | 98,89% | 15,01% | 26,06% | 98,39% |
| ToN-IoT | 7.508.008 | 61,48% | 47,18% | 84,01% | 17,40% | 28,82% | 80,33% |

- **BoT-IoT:** Phát hiện 231.378 mẫu tấn công và bỏ sót 1.310.302 mẫu. AP cao hơn tỷ lệ Attack 0,08 điểm phần trăm.
- **ToN-IoT:** Phát hiện 802.980 mẫu tấn công và bỏ sót 3.812.949 mẫu. AP cao hơn tỷ lệ Attack 18,85 điểm phần trăm. [Ma trận nhầm lẫn ToN-IoT](outputs/tables/unsw_to_toniot_confusion_matrix.csv)

## Các điểm cần phối hợp A (chưa gửi tin nhắn thay người dùng)

1. Đã chốt với A: dùng model 04b (`unsw_lgbm_optuna.joblib`, SHA-256 bắt đầu bằng `ce5f6e2b`); notebook 05, 06, 07, 09, 10 đều chạy trên file này. Artifact đã đưa lên nhánh `b-review`; chờ A pull và xác nhận hash trên máy A. Không train lại chỉ để khớp số.
2. Robustness: khi tích hợp báo cáo, dùng tên SHAP-guided perturbation và nêu rõ phạm vi kết quả trên UNSW validation.
3. DP: baseline LR thường cùng thiết lập và ngưỡng đã có trong 08; còn cần ghi rõ DP cho bước nào; không suy ra toàn pipeline là DP. Tách môi trường DP khỏi môi trường model.
4. Khi tích hợp: B phụ trách giải thích/drift, hỗ trợ review privacy; báo cáo B viết Data+Model+robustness theo phân công. Chưa bắt đầu giai đoạn này khi chưa được người dùng xác nhận.

## Thứ tự tiếp theo cần người dùng xác nhận

1. Hậu kiểm batch 1 đã chốt.
2. Review phối hợp A, sau đó xin xác nhận bước tích hợp/báo cáo.

Không tự chạy pipeline, cài thư viện, git commit/push hoặc nhắn A. Mỗi bước chạy thí nghiệm sẽ do người dùng thực hiện.
