# REPP-NIDS: Robust – Explainable – Privacy-Preserving Network Intrusion Detection System

Hệ thống phát hiện xâm nhập mạng (NIDS) đa lớp, xây dựng trên nền **LightGBM + Optuna + SHAP**, có khả năng **chống chịu tấn công đối kháng (adversarial robustness)**, **bảo vệ quyền riêng tư (Differential Privacy)** và **giám sát model drift**.

Kiến trúc và phương pháp dựa theo bài báo *"Robust Explainable Privacy-Preserving (REPP) Intrusion-Detection System"* (AECE 2025) — xem `ý tưởng chính/`. Có tham khảo thêm 3 bài báo về **cross-dataset generalization** cho NIDS — xem `ý tưởng bổ trợ/`. Chi tiết kế hoạch triển khai và phân công xem tại [`KE_HOACH_XAY_DUNG_MO_HINH.md`](./KE_HOACH_XAY_DUNG_MO_HINH.md).

---

## 1. Kiến trúc pipeline

```
┌─────────────────┐   ┌──────────────────┐   ┌────────────────────────┐   ┌───────────────────────┐
│  Data            │   │  Model            │   │  Explainable Threat    │   │  Privacy-Aware         │
│  Engineering      │→ │  Development       │→ │  Intelligence          │→ │  Deployment            │
│                  │   │                   │   │                        │   │                       │
│ • Impute/Scale    │   │ • RF + SHAP        │   │ • SHAP (global/local)  │   │ • Differential Privacy │
│ • Label encode    │   │   feature select    │   │ • SHAP-guided FGSM     │   │   (Laplace, ε quét)   │
│ • Adaptive        │   │   (top 5/10/15/20) │   │   (ε 0.01/0.05/0.1)    │   │ • Drift monitoring     │
│   Stratified      │   │ • Tomek+SMOTE      │   │ • Logistic Regression  │   │   (KS-test + SHAP      │
│   Sampling        │   │ • LightGBM + Optuna │   │   alert layer          │   │   variance)            │
└─────────────────┘   └──────────────────┘   └────────────────────────┘   └───────────────────────┘
```

(Thực nghiệm phụ, điểm cộng): **Cross-dataset generalization** — train trên 1 bộ, test chéo trên 2 bộ còn lại + phân tích KDE/PCA (xem `ý tưởng bổ trợ/`).

---

## 2. Dữ liệu (`data/`)

3 bộ NetFlow v3 (NF-UQ-NIDS family), cùng schema **48 đặc trưng + `Label` (nhị phân) + `Attack` (đa lớp)**, không chứa IP/MAC:

| File | Định dạng | Dataset gốc | Số dòng | Số lớp tấn công |
|---|---|---|---|---|
| `NF-UNSW-NB15-v3-final.csv` | CSV | NF-UNSW-NB15 | ~1.57M | 10 (Benign + 9 loại tấn công) |
| `NF-BoT-IoT-v3-final.csv` | CSV | NF-BoT-IoT | ~1.57M | 5 (Benign + 4 loại tấn công) |
| `dedup.parquet` | Parquet | NF-ToN-IoT (đã dedup) | ~7.51M | 10 (Benign + 9 loại tấn công) |

> Bộ dữ liệu chính dùng để xây model: **NF-UNSW-NB15-v3**. Hai bộ còn lại dùng làm tập test độc lập / thực nghiệm cross-dataset. Lưu ý: parquet toàn `int64`, 2 file CSV có 3 cột `float64` và một ít `NaN` — xử lý bằng hàm `load_dataset()` trong `scripts/common.py` (impute median + ép dtype đồng nhất). Không bắt buộc chuyển đổi định dạng giữa 3 file.

---

## 3. Cấu trúc thư mục

```
xây dựng mô hình/
├── README.md                    # file này
├── KE_HOACH_XAY_DUNG_MO_HINH.md # kế hoạch & phân công chi tiết 12 tuần
├── ý tưởng chính/                # paper kiến trúc REPP (tham chiếu bắt buộc)
├── ý tưởng bổ trợ/                # 3 paper cross-dataset generalization (tham khảo thêm)
├── data/                         # dữ liệu gốc (KHÔNG sửa trực tiếp)
├── data_processed/                # output sau tiền xử lý (parquet: train/val/test đã sạch)
├── notebooks/
│   ├── 01_eda.ipynb
│   ├── 02_preprocessing_sampling.ipynb
│   ├── 03_feature_selection.ipynb
│   ├── 04_model_lightgbm_optuna.ipynb
│   ├── 05_shap_explainability.ipynb
│   ├── 06_adversarial_fgsm.ipynb
│   ├── 07_alert_layer_logreg.ipynb
│   ├── 08_differential_privacy.ipynb
│   ├── 09_drift_monitoring.ipynb
│   └── 10_cross_dataset_eval.ipynb
├── scripts/
│   └── common.py                 # load_dataset(), tiền xử lý, metrics dùng chung
├── models/                       # model.joblib, best_params.json
└── outputs/
    ├── tables/                   # bảng kết quả CSV
    └── figures/                  # biểu đồ PNG (SHAP, correlation, privacy–utility...)
```

---

## 4. Cài đặt môi trường

```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate

pip install pandas numpy pyarrow scikit-learn lightgbm optuna shap imbalanced-learn matplotlib seaborn
# Differential Privacy: tự cài cơ chế Laplace (numpy) hoặc dùng diffprivlib
pip install diffprivlib
```

Yêu cầu: Python ≥ 3.10. `dedup.parquet` (~7.5 triệu dòng) cần máy có tối thiểu ~8–16GB RAM trống khi nạp + sampling.

---

## 5. Thứ tự chạy pipeline

1. `notebooks/01_eda.ipynb` — thống kê, phân phối lớp, missing/inf, tương quan đặc trưng.
2. `notebooks/02_preprocessing_sampling.ipynb` — impute, scale, label-encode, adaptive stratified sampling → ghi ra `data_processed/`.
3. `notebooks/03_feature_selection.ipynb` — RF + SHAP chọn top-K đặc trưng; Tomek Links + SMOTE cân bằng tập train.
4. `notebooks/04_model_lightgbm_optuna.ipynb` — baseline LightGBM → tuning Optuna → model cuối lưu vào `models/`.
5. `notebooks/05_shap_explainability.ipynb` → `06_adversarial_fgsm.ipynb` → `07_alert_layer_logreg.ipynb` — giải thích mô hình, kiểm thử đối kháng, lớp cảnh báo.
6. `notebooks/08_differential_privacy.ipynb` → `09_drift_monitoring.ipynb` — bảo vệ riêng tư, giám sát drift.
7. (Tùy chọn) `notebooks/10_cross_dataset_eval.ipynb` — train/test chéo giữa 3 bộ dữ liệu.

Mọi notebook đều import hàm dùng chung từ `scripts/common.py` — không copy/paste code tiền xử lý giữa các notebook.

---

## 6. Kết quả

### Feature selection BoT-IoT

[Notebook 03c](notebooks/03c_feature_selection_botiot.ipynb) xếp hạng đặc trưng bằng Random Forest và TreeSHAP trên 20% dữ liệu, rồi so sánh các giá trị K bằng CV phân tầng 5 fold trên 80% còn lại.

| K | Macro-F1 CV (trung bình ± SD) | F1 Theft trung bình | Trùng top-K UNSW |
|---:|---:|---:|---:|
| 5 | 0,8393 ± 0,0411 | 0,6275 | 0/5 |
| 10 | 0,9170 ± 0,0032 | 0,9607 | 1/10 |
| 15 | 0,9179 ± 0,0038 | 0,9728 | 4/15 |
| **20** | **0,9206 ± 0,0030** | 0,9688 | 9/20 |

Chọn **K = 20** theo Macro-F1 trung bình cao nhất trong bốn cấu hình. K = 15 có F1 Theft cao nhất. [Xếp hạng SHAP](outputs/tables/botiot_shap_feature_ranking.csv) · [Kết quả CV](outputs/tables/botiot_topk_cv_results.csv) · [Độ trùng với UNSW](outputs/tables/botiot_unsw_topk_overlap.csv)

### Robustness trên UNSW validation

[Notebook 06](notebooks/06_adversarial_fgsm.ipynb) đánh giá SHAP-guided perturbation trên 120.070 mẫu validation với LightGBM Optuna của notebook 04b (SHA-256 bắt đầu bằng `ce5f6e2b`). [Kết quả tổng hợp](outputs/tables/unsw_shap_guided_robustness_overall.csv)

| ε | Accuracy | Macro-F1 |
|---:|---:|---:|
| 0 (dữ liệu sạch) | 98,21% | 0,6554 |
| 0,01 | 93,79% | 0,1213 |
| 0,05 | 93,77% | 0,1175 |
| 0,10 | 93,77% | 0,1162 |

### Đánh giá nhị phân UNSW → BoT-IoT và ToN-IoT

[Notebook 10](notebooks/10_cross_dataset_eval.ipynb) dùng model 04b (SHA-256 bắt đầu bằng `ce5f6e2b`), bộ tiền xử lý UNSW và ngưỡng Attack 0,5. Precision, Recall và F1 trong bảng được tính cho lớp Attack. AP là Average Precision. [Bảng tổng hợp](outputs/tables/unsw_cross_dataset_binary_comparison.csv) · [Ma trận nhầm lẫn ToN-IoT](outputs/tables/unsw_to_toniot_confusion_matrix.csv)

| Tập đánh giá | Số mẫu | Accuracy | Precision | Recall | F1 | AP |
|---|---:|---:|---:|---:|---:|---:|
| UNSW test | 120.071 | 100,00% | 99,99% | 100,00% | 99,99% | 100,00% |
| BoT-IoT | 1.568.212 | 16,28% | 98,89% | 15,01% | 26,06% | 98,39% |
| ToN-IoT | 7.508.008 | 47,18% | 84,01% | 17,40% | 28,82% | 80,33% |

### Tổng hợp mô hình chính (UNSW-NB15, một hạt giống)

| Thí nghiệm | Accuracy | Macro-F1 | Ghi chú |
|---|---:|---:|---|
| LightGBM, toàn bộ 48 đặc trưng | chưa chạy | chưa chạy | Chưa có thí nghiệm này trong repo |
| LightGBM baseline, top-20 đặc trưng (SHAP) | 97,57% | 0,5228 | Tập validation |
| LightGBM + Optuna, top-20 đặc trưng (SHAP) | 98,21% | 0,6554 | Tập validation, notebook 04b |
| LightGBM + Optuna, top-20, CV 5 fold | 98,14% ± 0,01 | 0,6335 ± 0,0080 | Notebook 04b |

Differential Privacy áp dụng cho Logistic Regression nhị phân 5 đặc trưng (notebook 08), không phải cho LightGBM. Số liệu trên tập validation, một hạt giống, ngưỡng 0,5.

| Mô hình | Accuracy | F1 (lớp Attack) | Ghi chú |
|---|---:|---:|---|
| LR thường (không DP) | 99,96% | 0,9970 | Baseline |
| DP-LR, ε = 0,1 | 99,89% | 0,9917 | 83 dự đoán khác baseline |
| DP-LR, ε = 0,5; 1; 2; 5 | 99,96% | 0,9970 | Dự đoán không đổi so với baseline |

## 7. Phân công

Xem chi tiết phân công đan xen theo tuần (Người A / Người B) tại [`KE_HOACH_XAY_DUNG_MO_HINH.md`](./KE_HOACH_XAY_DUNG_MO_HINH.md), mục 2–3.

## 8. Tài liệu tham khảo

- Paper kiến trúc chính: `ý tưởng chính/` (REPP, AECE 2025).
- Paper bổ trợ: `ý tưởng bổ trợ/` — DomainBed (2007.01434), DI-NIDS (2210.08252), Cross-Dataset Generalization for NIDS (2402.10974).
