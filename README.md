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

## 6. Kết quả (điền sau khi chạy xong)

| Thí nghiệm | Accuracy | Macro-F1 | Ghi chú |
|---|---|---|---|
| LightGBM — toàn bộ đặc trưng | | | |
| LightGBM — top-K đặc trưng (SHAP) | | | |
| Dưới tấn công FGSM (ε = 0.01 / 0.05 / 0.1) | | | |
| Với Differential Privacy (ε = 0.1 → 5.0) | | | |
| Cross-dataset (train UNSW → test BoT-IoT / ToN-IoT) | | | |

---

## 7. Phân công

Xem chi tiết phân công đan xen theo tuần (Người A / Người B) tại [`KE_HOACH_XAY_DUNG_MO_HINH.md`](./KE_HOACH_XAY_DUNG_MO_HINH.md), mục 2–3.

## 8. Tài liệu tham khảo

- Paper kiến trúc chính: `ý tưởng chính/` (REPP, AECE 2025).
- Paper bổ trợ: `ý tưởng bổ trợ/` — DomainBed (2007.01434), DI-NIDS (2210.08252), Cross-Dataset Generalization for NIDS (2402.10974).
