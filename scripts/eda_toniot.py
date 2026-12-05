"""
EDA cho ToN-IoT (dedup.parquet) — phần việc của B, Giai đoạn 0 (Tuần 1-2).

Máy chạy có RAM hạn chế (~4GB) trong khi dedup.parquet có 7.5 triệu dòng,
nên chiến lược:
  - Phân phối lớp (Attack, Label): đọc full nhưng chỉ 2 cột -> rẻ.
  - Missing/inf + tương quan đặc trưng: lấy mẫu ngẫu nhiên theo row-group
    (pyarrow) thay vì load hết 7.5 triệu dòng x 48 cột vào RAM.

Output ghi vào outputs/tables/ và outputs/figures/ (naming có prefix toniot_
để không đè lên phần EDA UNSW/BoT-IoT mà A sẽ làm).
"""

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from common import LABEL_COL, ATTACK_COL, feature_columns, basic_quality_report

PARQUET_PATH = ROOT / "data" / "dedup.parquet"
TABLES_DIR = ROOT / "outputs" / "tables"
FIGS_DIR = ROOT / "outputs" / "figures"
TABLES_DIR.mkdir(parents=True, exist_ok=True)
FIGS_DIR.mkdir(parents=True, exist_ok=True)

SAMPLE_ROWS = 300_000  # đủ lớn để EDA đáng tin, đủ nhỏ để chạy trong ~4GB RAM
RANDOM_STATE = 42


def main():
    pf = pq.ParquetFile(PARQUET_PATH)
    print(f"[info] dedup.parquet: {pf.metadata.num_rows:,} dong, "
          f"{pf.metadata.num_row_groups} row groups, {len(pf.schema_arrow)} cot")

    # ---- 1. Phan phoi lop: doc full nhung chi 2 cot (re ve RAM) ----
    print("[1/4] Doc cot Label + Attack (full 7.5M dong, 2 cot)...")
    df_labels = pf.read(columns=[LABEL_COL, ATTACK_COL]).to_pandas()

    label_dist = df_labels[LABEL_COL].value_counts().sort_index()
    attack_dist = df_labels[ATTACK_COL].value_counts()
    label_dist.to_csv(TABLES_DIR / "toniot_label_distribution.csv", header=["count"])
    attack_dist.to_csv(TABLES_DIR / "toniot_class_distribution.csv", header=["count"])
    print("  Label distribution:\n", label_dist.to_string())
    print("  Attack distribution:\n", attack_dist.to_string())

    fig, ax = plt.subplots(figsize=(9, 5))
    attack_dist.sort_values().plot(kind="barh", ax=ax, color="#4C72B0")
    ax.set_xlabel("So dong")
    ax.set_title("ToN-IoT (dedup.parquet) - Phan phoi lop Attack")
    plt.tight_layout()
    fig.savefig(FIGS_DIR / "toniot_fig_class_distribution.png", dpi=130)
    plt.close(fig)

    del df_labels

    # ---- 2. Lay mau ngau nhien theo row-group de EDA numeric ----
    print(f"[2/4] Lay mau ~{SAMPLE_ROWS:,} dong (ngau nhien theo row-group) de EDA numeric...")
    rng = np.random.default_rng(RANDOM_STATE)
    n_groups = pf.metadata.num_row_groups
    frac_per_group = min(1.0, SAMPLE_ROWS / pf.metadata.num_rows)

    chunks = []
    for i in range(n_groups):
        tbl = pf.read_row_group(i)
        n = tbl.num_rows
        k = max(1, int(round(n * frac_per_group)))
        idx = rng.choice(n, size=min(k, n), replace=False)
        chunks.append(tbl.take(idx).to_pandas())
    df_sample = pd.concat(chunks, ignore_index=True)
    del chunks
    print(f"  Mau thu duoc: {df_sample.shape}")

    numeric_cols = feature_columns(df_sample)
    df_sample[numeric_cols] = df_sample[numeric_cols].astype("float32")

    # ---- 3. Missing / inf / min-max ----
    print("[3/4] Kiem tra missing/inf...")
    qa = basic_quality_report(df_sample)
    qa.to_csv(TABLES_DIR / "toniot_data_quality.csv", index=False)
    n_missing_total = int(df_sample[numeric_cols].isna().sum().sum())
    n_inf_total = int(np.isinf(df_sample[numeric_cols].to_numpy(dtype="float64")).sum())
    print(f"  Tong o missing: {n_missing_total} | Tong o inf: {n_inf_total}")

    # ---- 4. Tuong quan dac trung (tren mau) ----
    print("[4/4] Tinh ma tran tuong quan...")
    corr = df_sample[numeric_cols].corr(numeric_only=True)
    corr.to_csv(TABLES_DIR / "toniot_correlation_matrix.csv")

    # Cap feature tuong quan cao (|r| > 0.9), giong muc dich trong README/KE_HOACH
    high_corr_pairs = []
    cols = corr.columns.tolist()
    for i in range(len(cols)):
        for j in range(i + 1, len(cols)):
            r = corr.iloc[i, j]
            if pd.notna(r) and abs(r) > 0.9:
                high_corr_pairs.append((cols[i], cols[j], round(float(r), 4)))
    pd.DataFrame(high_corr_pairs, columns=["feature_1", "feature_2", "corr"]).sort_values(
        "corr", key=abs, ascending=False
    ).to_csv(TABLES_DIR / "toniot_high_corr_pairs.csv", index=False)
    print(f"  So cap tuong quan cao (|r|>0.9): {len(high_corr_pairs)}")

    fig, ax = plt.subplots(figsize=(14, 12))
    im = ax.imshow(corr, cmap="coolwarm", vmin=-1, vmax=1)
    ax.set_xticks(range(len(cols)))
    ax.set_yticks(range(len(cols)))
    ax.set_xticklabels(cols, rotation=90, fontsize=6)
    ax.set_yticklabels(cols, fontsize=6)
    ax.set_title("ToN-IoT (mau 300k dong) - Ma tran tuong quan 48 dac trung")
    fig.colorbar(im, ax=ax, shrink=0.8)
    plt.tight_layout()
    fig.savefig(FIGS_DIR / "toniot_fig_correlation.png", dpi=130)
    plt.close(fig)

    print("\n[done] Da ghi ket qua vao outputs/tables/toniot_*.csv va outputs/figures/toniot_fig_*.png")


if __name__ == "__main__":
    main()
