# Hướng dẫn xây dựng mô hình — Dự án NIDS Đa lớp (REPP: Robust – Explainable – Privacy-Preserving)
**Phân công công việc đan xen cho 2 người | Dựa trên ý tưởng chính (paper AECE 2025) + dữ liệu trong `xây dựng mô hình/data`**

---

## 0. Tóm tắt những gì đã đọc được trong folder

### 0.1. Folder `ý tưởng chính/` — kiến trúc mô hình cần xây (trích từ paper *"Robust Explainable Privacy-Preserving (REPP) intrusion-detection system"*, AECE 2025)

Pipeline gồm **4 giai đoạn chính**:

1. **Data Engineering**: thu thập dữ liệu → tiền xử lý (impute missing/infinite bằng median, Min-Max scaling, label-encode nhãn tấn công) → **Adaptive (stratified) Sampling** để giữ lại các lớp hiếm (vd. lớp chỉ chiếm 0.07%) khi dữ liệu quá lớn.
2. **Model Development**:
   - Xử lý mất cân bằng lớp bằng **Tomek Links (undersampling majority) + SMOTE (oversampling minority)**.
   - **Feature selection động**: Random Forest + SHAP, thử số lượng đặc trưng **5 / 10 / 15 / 20**, đánh giá ổn định bằng **5-fold cross-validation** trên nhiều bộ dữ liệu.
   - **Huấn luyện LightGBM đa lớp**, tối ưu siêu tham số bằng **Optuna** (TPE sampler, ~50 trials, 3-fold CV, tối ưu multi-class log-loss / macro-F1).
   - Đánh giá bằng 5-fold stratified CV: accuracy, macro-F1, precision, recall.
3. **Explainable Threat Intelligence**:
   - **SHAP** (TreeExplainer) — summary plot + force plot ở mức global và local.
   - **Kiểm thử đối kháng (adversarial robustness)**: tấn công **FGSM theo hướng dẫn của SHAP** ở các mức nhiễu ε = 0.01 / 0.05 / 0.1, đo sụt giảm accuracy/F1.
   - Một **lớp Logistic Regression thứ hai** dùng SHAP để sinh cảnh báo (alert) theo các đặc trưng quan trọng nhất, phục vụ giám sát/log.
4. **Privacy-Aware Deployment**:
   - **Differential Privacy (cơ chế Laplace)** áp lên lớp Logistic Regression, thử nhiều mức ngân sách riêng tư ε = 0.1 → 5.0, đo đánh đổi privacy–utility.
   - **Giám sát model drift**: kiểm định **Kolmogorov–Smirnov (KS test)** + theo dõi phương sai SHAP values theo thời gian để biết khi nào cần train lại.

Kết quả tham chiếu trong paper (trên CICIDS2017, không phải dữ liệu của mình, chỉ để đối chiếu): Accuracy ~98.1–98.35%, macro-F1 ~0.70–0.78 (79 đặc trưng vs top-20); dưới tấn công FGSM còn ~82% acc; với DP ε=1.0 còn ~91.2% acc, ε=0.1 còn ~85.5% acc.

### 0.2. Folder `ý tưởng bổ trợ/` — 3 paper tham khảo thêm
- **DomainBed** (*In Search of Lost Domain Generalization*, 2007.01434) — khung đánh giá domain generalization chuẩn.
- **DI-NIDS** (*Domain Invariant NIDS*, 2210.08252) — học đặc trưng bất biến giữa các bộ dữ liệu NIDS.
- **On the Cross-Dataset Generalization of ML for NIDS** (2402.10974) — đã có slide thuyết trình, và slide này **tự liên hệ trực tiếp đến dự án LightGBM+SHAP** của nhóm (within-dataset vs cross-dataset, feature selection bằng mRMR, phân tích KDE/PCA).

→ Ý nghĩa: ngoài việc xây REPP đúng như "ý tưởng chính" (yêu cầu chính của bạn), nhóm nên **tận dụng 3 bộ dữ liệu sẵn có để đánh giá cross-dataset generalization** như một thực nghiệm phụ (không bắt buộc, nhưng là điểm cộng lớn cho báo cáo và rất dễ làm vì dữ liệu đã có sẵn).

### 0.3. Folder `data/` — dữ liệu đã có sẵn, dùng ngay được, **không cần đổi định dạng**

| File | Định dạng | Dataset | Số dòng | Số đặc trưng | Nhãn `Attack` (phân bố) |
|---|---|---|---|---|---|
| `NF-UNSW-NB15-v3-final.csv` | CSV | NF-UNSW-NB15 (NetFlow v3) | 1,574,457 | 48 numeric + Label(nhị phân) + Attack(đa lớp) | Benign 1,474,441; Exploits 40,540; Fuzzers 26,987; Reconnaissance 11,920; Generic 7,612; DoS 5,384; Backdoor 3,885; Shellcode 2,316; Analysis 1,226; Worms 146 → **10 lớp**, mất cân bằng mạnh |
| `NF-BoT-IoT-v3-final.csv` | CSV | NF-BoT-IoT (NetFlow v3) | 1,568,212 | như trên | Reconnaissance 899,045; DoS 354,734; DDoS 287,453; Benign 26,532; Theft 448 → **5 lớp**, Benign là thiểu số (ngược UNSW), Theft cực hiếm |
| `dedup.parquet` | Parquet | NF-ToN-IoT-v3 đã khử trùng lặp | 7,508,008 | như trên | Benign 2,892,079; xss 2,578,891; password 697,236; ddos 537,894; injection 348,535; scanning 226,614; dos 198,356; Backdoor 20,649; mitm 4,928; ransomware 2,826 → **10 lớp** |

**Đã kiểm tra khớp nhau chưa? → Đã khớp về schema, có 1 điểm cần xử lý ở bước tiền xử lý:**

- ✅ **Tên cột, thứ tự cột, số lượng cột (48 đặc trưng + Label + Attack) giống hệt nhau 100%** giữa cả 3 file — không cần đổi tên/map lại cột.
- ✅ **Cột `Label` đã cùng quy ước nhị phân 0/1** (0 = benign, 1 = attack) ở cả 2 file CSV đã kiểm tra trực tiếp — dùng chung được ngay.
- ⚠️ **Kiểu dữ liệu (dtype) hơi lệch nhau**: `dedup.parquet` lưu toàn bộ 47 cột numeric dưới dạng `int64`, trong khi 2 file CSV có 46 cột `int64` + **3 cột `float64`** (thường là các cột *_AVG_THROUGHPUT/IAT có giá trị trung bình). Khi gộp 3 bộ hoặc viết hàm load chung, cần **ép kiểu (cast) đồng nhất** (ví dụ tất cả về `float32`/`float64`) ngay trong bước tiền xử lý, nếu không sẽ lỗi hoặc sai lệch khi concat.
- ⚠️ **2 file CSV có một lượng nhỏ `NaN`** (kiểm tra 200.000 dòng đầu: UNSW ~22.6k ô NaN, BoT-IoT ~1.2k ô NaN trong các cột numeric; không có `inf`). `dedup.parquet` cần kiểm tra lại tương tự (chưa quét toàn bộ vì file lớn) — nhưng bước **impute bằng median** vốn đã nằm sẵn trong pipeline (ý tưởng chính) nên cứ áp dụng chung, không phải việc phát sinh thêm.
- **Không cần đổi 2 file CSV sang Parquet để chạy được** — `pandas.read_csv` / `pandas.read_parquet` đều đọc tốt, chỉ cần 1 hàm loader chung (`load_dataset(name)` trong `scripts/common.py`) tự nhận diện đuôi file và trả về cùng 1 DataFrame đã chuẩn hoá dtype.
- **Khuyến nghị (không bắt buộc, chỉ để chạy nhanh hơn)**: sau khi tiền xử lý xong ở Giai đoạn 1, hãy **lưu lại cả 3 bộ dưới dạng Parquet** trong `data_processed/` (đọc/ghi Parquet nhanh hơn CSV 5–10 lần với dữ liệu triệu dòng, và nén nhỏ hơn nhiều). Đây là việc tự nhiên xảy ra khi làm bước tiền xử lý, không phải bước riêng.
- `dedup.parquet` (ToN-IoT) rất lớn (7.5 triệu dòng) → **bắt buộc phải Adaptive Stratified Sampling** trước khi train (đúng bước mô tả trong paper), nếu không sẽ tràn RAM / quá chậm.
- Theft (448 dòng / 1.57 triệu) và Worms (146 dòng) là các lớp cực hiếm → cần SMOTE/Tomek Links xử lý cẩn thận, và nên theo dõi riêng F1 của các lớp này.
- **Không có cột IP/MAC** trong cả 3 file → bước "ẩn danh hóa thô" (hash/drop IP) trong `kế hoạch prj1.pdf` cũ coi như đã xong sẵn, tập trung ngay vào Differential Privacy thật.

**Khuyến nghị chọn bộ dữ liệu chính**: dùng **NF-UNSW-NB15-v3** làm bộ dữ liệu chính để xây toàn bộ pipeline REPP (nhiều lớp, mất cân bằng tương tự CICIDS2017 trong paper gốc → dễ so sánh kết quả). Dùng **NF-BoT-IoT-v3** và **NF-ToN-IoT-v3 (dedup.parquet)** làm bộ test độc lập / thực nghiệm cross-dataset.

---

## 1. Nguyên tắc phân công: ĐAN XEN thay vì chia 2 nửa riêng biệt

Thay vì một người ôm trọn "Data & Model" và người kia ôm trọn "XAI & Privacy" từ đầu đến cuối (dễ dẫn đến 1 người không hiểu phần còn lại khi bảo vệ đồ án), bản cập nhật này **chia nhỏ theo từng cặp việc trong mỗi giai đoạn và luân phiên vai trò "chủ trì" giữa 2 người qua các tuần**. Nguyên tắc:

- Mỗi giai đoạn đều có **việc của A và việc của B chạy song song**, hai việc đó **khớp vào nhau** ở cuối giai đoạn (một người làm input, một người làm phần dùng input đó hoặc làm một nhánh thử nghiệm song song để so sánh).
- Vai trò "chủ trì tổng hợp/viết báo cáo giai đoạn" **đổi luân phiên** giữa A và B qua từng giai đoạn.
- Cả 2 người đều **đụng tay vào cả 4 mảng** (tiền xử lý, model, XAI/adversarial, privacy) ít nhất 1 lần — khi bảo vệ đồ án, ai cũng trả lời được mọi phần.

---

## 2. Lịch trình 12 tuần — phân công đan xen theo tuần

### Giai đoạn 0 — Chuẩn bị chung (Tuần 1–2) — CẢ HAI NGƯỜI

| Việc | Người A | Người B |
|---|---|---|
| Đọc paper "ý tưởng chính", ghi chú công thức/tham số | ✔ | ✔ |
| Cài môi trường chung: `lightgbm`, `optuna`, `shap`, `imbalanced-learn`, `scikit-learn`, `pyarrow`, cơ chế Laplace (tự viết hoặc `diffprivlib`) | ✔ | ✔ |
| Viết `scripts/common.py`: hàm `load_dataset()` đọc được cả CSV lẫn Parquet, tự ép kiểu dtype đồng nhất (xem mục 0.3) | Viết khung hàm | Review + viết unit test nhỏ |
| EDA cả 3 file: phân phối lớp, NaN, tương quan đặc trưng (Fig. 2 trong paper) | EDA trên UNSW-NB15 + BoT-IoT | EDA trên ToN-IoT (dedup.parquet) — vì file lớn, cần xử lý riêng (đọc theo cột/sample trước) |
| Chốt bộ dữ liệu chính + bộ test cross-dataset | ✔ (đề xuất) | ✔ (phản biện, chốt cùng) |

**Deliverable cuối Tuần 2**: `common.py` dùng chung, báo cáo EDA 3 bộ dữ liệu, quyết định bộ dữ liệu chính thức.

### Giai đoạn 1 — Data Engineering (Tuần 3)

| Việc | Người A | Người B |
|---|---|---|
| Impute missing bằng median + Min-Max scaling + label-encode | **Chủ trì** (viết pipeline) | Review + chạy kiểm tra lại trên ToN-IoT (dễ lệch dtype nhất) |
| Adaptive Stratified Sampling (đặc biệt cho `dedup.parquet` 7.5 triệu dòng) | Hỗ trợ | **Chủ trì** (vì B đã quen dữ liệu ToN-IoT từ tuần trước) |
| Train/Val/Test split (stratified) | ✔ | ✔ |
| Lưu lại dạng Parquet vào `data_processed/` | ✔ | ✔ |
| Viết báo cáo mục "Data Engineering" (nháp) | | **Chủ trì viết** |

**Handoff**: B bàn giao cho A bộ dữ liệu ToN-IoT đã sample xong + A bàn giao cho B pipeline impute/scale chuẩn để B áp cho ToN-IoT.

### Giai đoạn 2 — Feature Selection & Class Imbalance (Tuần 4)

| Việc | Người A | Người B |
|---|---|---|
| Random Forest + SHAP chọn top 5/10/15/20 đặc trưng, 5-fold CV so sánh | **Chủ trì** | Chạy song song trên bộ test (BoT-IoT) để kiểm tra feature selection có ổn định giữa các bộ dữ liệu không (liên hệ domain generalization) |
| Tomek Links + SMOTE cân bằng lớp (chỉ trên tập train) | Hỗ trợ | **Chủ trì** |
| Theo dõi riêng các lớp cực hiếm (Theft, Worms) trước/sau SMOTE | ✔ | ✔ |

**Deliverable**: bảng so sánh macro-F1 theo số đặc trưng (2 người cùng ký tên vì cùng chạy trên 2 bộ dữ liệu khác nhau); tập train đã resample; danh sách top-K đặc trưng cuối.

### Giai đoạn 3 — Model Development: LightGBM + Optuna (Tuần 5)

| Việc | Người A | Người B |
|---|---|---|
| Baseline LightGBM multi-class + đánh giá CV cơ bản | **Chủ trì** | Viết khung Optuna (objective function, search space) song song, chưa chạy full |
| Chạy Optuna tuning đầy đủ (50 trials, 3-fold CV) | Hỗ trợ chạy, review kết quả | **Chủ trì chạy + phân tích** |
| Đánh giá cuối bằng 5-fold stratified CV (accuracy, macro-F1, precision/recall per-class) | ✔ | ✔ |

**Deliverable**: Model LightGBM đã tune (`model.joblib` + `best_params.json`) + bảng kết quả kiểu Table I trong paper.

### Giai đoạn 4 — Explainable Threat Intelligence (Tuần 6–7)

| Việc | Người A | Người B |
|---|---|---|
| SHAP TreeExplainer: Summary plot (global) | Hỗ trợ | **Chủ trì** (B tiếp tục mạch "giải thích" tiếp nối Optuna) |
| SHAP Force/Waterfall plot cho 2–3 ca cụ thể (benign, tấn công phổ biến, tấn công hiếm) | **Chủ trì** (A quay lại vì A nắm rõ dữ liệu từng lớp từ Giai đoạn 2) | Hỗ trợ chọn ca minh họa |
| SHAP-guided FGSM: sinh nhiễu đối kháng theo 3 mức ε = 0.01/0.05/0.1, đo sụt accuracy/F1 | **Chủ trì** | Hỗ trợ, review số liệu |
| Lớp Logistic Regression thứ 2 + SHAP sinh alert (mô phỏng Security Dashboard) | Hỗ trợ | **Chủ trì** |

**Deliverable**: bộ biểu đồ SHAP (global+local), bảng robustness dưới FGSM, module sinh alert.

### Giai đoạn 5 — Privacy-Aware Deployment (Tuần 8–9)

| Việc | Người A | Người B |
|---|---|---|
| Differential Privacy (Laplace) trên lớp Logistic Regression, quét ε = {0.1, 0.5, 1.0, 2.0, 5.0} | **Chủ trì** (A thử mảng mới: privacy) | Hỗ trợ, review trade-off utility/privacy |
| Model drift monitoring: KS-test so sánh phân phối đặc trưng giữa các batch/bộ dữ liệu | Hỗ trợ | **Chủ trì** |
| Theo dõi phương sai SHAP values theo batch/thời gian | ✔ | ✔ |

**Deliverable**: bảng/biểu đồ accuracy–F1 theo ε (kiểu Fig. 4), báo cáo drift detection.

### Giai đoạn 6 — (Tùy chọn, điểm cộng) Cross-Dataset Generalization (Tuần 9–10)

| Việc | Người A | Người B |
|---|---|---|
| Train trên UNSW-NB15 → test chéo trên BoT-IoT | **Chủ trì** | |
| Train trên UNSW-NB15 → test chéo trên ToN-IoT (dedup.parquet) | | **Chủ trì** |
| Phân tích trực quan KDE/PCA giải thích gap within- vs cross-dataset (liên hệ slide `2402.10974`) | ✔ cùng phân tích phần của mình | ✔ cùng phân tích phần của mình |
| Tổng hợp bảng so sánh within vs cross-dataset | Đổi chéo review số liệu của nhau |

### Giai đoạn 7 — Tích hợp & Viết báo cáo (Tuần 11–12) — CẢ HAI NGƯỜI, đổi chéo phần viết

| Việc | Người A | Người B |
|---|---|---|
| Ghép toàn bộ pipeline thành luồng end-to-end tái chạy được | Chủ trì phần Data+Model+FGSM | Chủ trì phần Explainability+Privacy+Drift |
| Viết báo cáo — **mỗi người viết phần mình KHÔNG chủ trì ở các giai đoạn trước**, để bắt buộc hiểu toàn bộ pipeline | A viết phần Explainability+Privacy (B đã làm) | B viết phần Data+Model+FGSM (A đã làm) |
| Review chéo code của nhau | ✔ | ✔ |
| Gộp bảng kết quả tổng | ✔ | ✔ |
| Chuẩn bị slide, làm nét biểu đồ SHAP | ✔ | ✔ |
| Dọn repo, viết README, đẩy GitHub | ✔ | ✔ |

> Mẹo: việc "A viết phần B làm, B viết phần A làm" ở Giai đoạn 7 là **cách kiểm tra chéo tự nhiên** — nếu A không viết nổi phần Explainability vì không hiểu, nghĩa là cần ngồi lại trao đổi thêm trước khi nộp báo cáo.

---

## 3. Bảng tổng hợp "ai chủ trì gì" theo tuần (tóm tắt 1 trang)

| Tuần | Chủ đề | Người A chủ trì | Người B chủ trì |
|---|---|---|---|
| 1–2 | Chuẩn bị, EDA | EDA: UNSW-NB15, BoT-IoT | EDA: ToN-IoT (dedup.parquet) |
| 3 | Data Engineering | Impute/Scale/Encode pipeline | Adaptive Sampling (ToN-IoT) |
| 4 | Feature Selection & Imbalance | RF+SHAP feature selection | Tomek Links + SMOTE |
| 5 | Model Development | Baseline LightGBM | Optuna tuning |
| 6–7 | Explainability & Robustness | SHAP local (force/waterfall) + FGSM | SHAP global (summary) + Alert layer (Logistic Reg.) |
| 8–9 | Privacy & Drift | Differential Privacy (Laplace, quét ε) | Drift monitoring (KS-test) |
| 9–10 | Cross-dataset (điểm cộng) | Train UNSW → test BoT-IoT | Train UNSW → test ToN-IoT |
| 11–12 | Tích hợp & Báo cáo | Viết phần Explainability+Privacy (của B) | Viết phần Data+Model+FGSM (của A) |

---

## 4. Checklist deliverable cuối cùng (đối chiếu đúng "ý tưởng chính")

- [ ] Hàm loader dữ liệu chung đọc được cả CSV và Parquet, dtype đồng nhất
- [ ] Pipeline tiền xử lý tự động (impute, scale, label-encode, adaptive sampling)
- [ ] Bảng so sánh feature selection 5/10/15/20 đặc trưng
- [ ] Tập train đã xử lý mất cân bằng (Tomek+SMOTE)
- [ ] Model LightGBM đã tune bằng Optuna + bảng Accuracy/Macro-F1/Precision/Recall
- [ ] Bộ biểu đồ SHAP global (summary plot) + local (force/waterfall, ≥3 ca)
- [ ] Bảng robustness dưới SHAP-guided FGSM (3 mức ε)
- [ ] Lớp Logistic Regression + SHAP sinh alert (mô phỏng security dashboard)
- [ ] Bảng/biểu đồ Differential Privacy (accuracy–F1 theo ε)
- [ ] Báo cáo drift monitoring (KS-test + SHAP variance)
- [ ] (Điểm cộng) Bảng within-dataset vs cross-dataset trên 3 bộ NetFlow v3 + phân tích KDE/PCA
- [ ] Báo cáo hoàn chỉnh + slide + source code trên GitHub, mỗi người viết phần KHÔNG do mình chủ trì code (kiểm tra chéo hiểu bài)

---

## 5. Cấu trúc thư mục code đề xuất (trong `xây dựng mô hình/`)

```
xây dựng mô hình/
├── data/                        # đã có sẵn (giữ nguyên, không sửa trực tiếp)
├── data_processed/              # output Giai đoạn 1: parquet đã impute/scale/sample
├── notebooks/
│   ├── 01_eda.ipynb                     (chung)
│   ├── 02_preprocessing_sampling.ipynb  (A: pipeline, B: adaptive sampling ToN-IoT)
│   ├── 03_feature_selection.ipynb       (A: RF+SHAP, B: Tomek+SMOTE)
│   ├── 04_model_lightgbm_optuna.ipynb   (A: baseline, B: Optuna)
│   ├── 05_shap_explainability.ipynb     (A: local, B: global)
│   ├── 06_adversarial_fgsm.ipynb        (A chủ trì)
│   ├── 07_alert_layer_logreg.ipynb      (B chủ trì)
│   ├── 08_differential_privacy.ipynb    (A chủ trì)
│   ├── 09_drift_monitoring.ipynb        (B chủ trì)
│   └── 10_cross_dataset_eval.ipynb      (A: BoT-IoT, B: ToN-IoT)
├── scripts/
│   └── common.py                # load_dataset(), preprocessing, metrics — viết chung Tuần 1-2
├── models/                      # model.joblib, best_params.json
├── outputs/
│   ├── tables/                  # các bảng CSV kết quả
│   └── figures/                 # các biểu đồ PNG
└── README.md
```

---

### Ghi chú cuối
- Dữ liệu trong `data/` **không cần chuyển đổi định dạng để chạy được** — chỉ cần 1 hàm loader chung chuẩn hoá dtype (3 cột float64 ở CSV vs toàn int64 ở parquet). Việc chuyển sang Parquet sau tiền xử lý là **tối ưu tốc độ, không bắt buộc**.
- Vì dữ liệu NetFlow v3 đã không chứa IP/MAC, phần "ẩn danh hóa thô" trong `kế hoạch prj1.pdf` gốc coi như đã xong sẵn — tập trung thời gian vào Differential Privacy thật (đúng tinh thần "ý tưởng chính").
- Cách chia đan xen ở trên giúp cả 2 người đều hiểu toàn bộ 4 giai đoạn, thuận lợi khi bảo vệ đồ án hoặc khi 1 người vắng mặt giữa chừng.
