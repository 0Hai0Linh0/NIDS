"""Phân tích khám phá dữ liệu riêng cho bộ UNSW-NB15."""

from __future__ import annotations

import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
MPL_CACHE_DIR = ROOT / "outputs" / ".matplotlib_cache"
MPL_CACHE_DIR.mkdir(parents=True, exist_ok=True)
os.environ.setdefault("MPLCONFIGDIR", str(MPL_CACHE_DIR))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from common import ATTACK_COL, LABEL_COL, basic_quality_report, feature_columns

TABLES_DIR = ROOT / "outputs" / "tables"
FIGS_DIR = ROOT / "outputs" / "figures"
CHUNK_ROWS = 100_000
SAMPLE_FRAC = 0.20
RANDOM_STATE = 42
DATASET_NAME = "unsw"
CSV_FILE = "NF-UNSW-NB15-v3-final.csv"


def _high_correlation_pairs(corr: pd.DataFrame) -> pd.DataFrame:
    cols = corr.columns.tolist()
    pairs = [
        (cols[i], cols[j], float(corr.iloc[i, j]))
        for i in range(len(cols))
        for j in range(i + 1, len(cols))
        if pd.notna(corr.iloc[i, j]) and abs(corr.iloc[i, j]) > 0.9
    ]
    return pd.DataFrame(pairs, columns=["feature_1", "feature_2", "corr"]).sort_values(
        "corr", key=abs, ascending=False
    )


def run_dataset() -> None:
    name = DATASET_NAME
    filename = CSV_FILE
    path = ROOT / "data" / filename
    if not path.exists():
        raise FileNotFoundError(f"Không tìm thấy tệp: {path}")

    # Đọc dữ liệu theo từng khối; thống kê nhãn trên toàn bộ tập,\n    # chỉ giữ lại 20% số dòng để kiểm tra chất lượng và tương quan.
    label_counts = pd.Series(dtype="int64")
    attack_counts = pd.Series(dtype="int64")
    samples: list[pd.DataFrame] = []
    n_rows = 0
    for chunk_no, chunk in enumerate(
        pd.read_csv(path, chunksize=CHUNK_ROWS, low_memory=False)
    ):
        n_rows += len(chunk)
        label_counts = label_counts.add(chunk[LABEL_COL].value_counts(), fill_value=0)
        attack_counts = attack_counts.add(chunk[ATTACK_COL].value_counts(), fill_value=0)
        sampled = chunk.sample(frac=SAMPLE_FRAC, random_state=RANDOM_STATE + chunk_no)
        samples.append(sampled)
        print(f"[{name}] Đã đọc {n_rows:,} dòng...")

    label_counts = label_counts.sort_index().astype("int64")
    attack_counts = attack_counts.sort_values(ascending=False).astype("int64")
    df_sample = pd.concat(samples, ignore_index=True)
    del samples
    cols = feature_columns(df_sample)
    df_sample[cols] = df_sample[cols].apply(pd.to_numeric, errors="coerce").astype("float32")

    prefix = name
    label_counts.to_csv(TABLES_DIR / f"{prefix}_label_distribution.csv", header=["count"])
    attack_counts.to_csv(TABLES_DIR / f"{prefix}_class_distribution.csv", header=["count"])
    quality = basic_quality_report(df_sample)
    quality.to_csv(TABLES_DIR / f"{prefix}_data_quality.csv", index=False)

    corr = df_sample[cols].corr(numeric_only=True)
    corr.to_csv(TABLES_DIR / f"{prefix}_correlation_matrix.csv")
    high_corr = _high_correlation_pairs(corr)
    high_corr.to_csv(TABLES_DIR / f"{prefix}_high_corr_pairs.csv", index=False)

    fig, ax = plt.subplots(figsize=(9, 5))
    attack_counts.sort_values().plot(kind="barh", ax=ax, color="#4C72B0")
    ax.set_xlabel("Số dòng")
    ax.set_title(f"Phân bố nhãn Attack - {name.upper()}")
    fig.tight_layout()
    fig.savefig(FIGS_DIR / f"{prefix}_fig_class_distribution.png", dpi=130)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(14, 12))
    im = ax.imshow(corr, cmap="coolwarm", vmin=-1, vmax=1)
    ax.set_xticks(range(len(cols)))
    ax.set_yticks(range(len(cols)))
    ax.set_xticklabels(cols, rotation=90, fontsize=6)
    ax.set_yticklabels(cols, fontsize=6)
    ax.set_title(f"Tương quan (mẫu {len(df_sample):,} dòng) - {name.upper()}")
    fig.colorbar(im, ax=ax, shrink=0.8)
    fig.tight_layout()
    fig.savefig(FIGS_DIR / f"{prefix}_fig_correlation.png", dpi=130)
    plt.close(fig)

    missing_total = int(df_sample[cols].isna().sum().sum())
    inf_total = int(np.isinf(df_sample[cols].to_numpy(dtype="float64")).sum())
    print(f"\n[{name}] Tổng số dòng: {n_rows:,}; số dòng lấy mẫu: {len(df_sample):,}")
    print("Phân bố nhãn Label:\n", label_counts.to_string())
    print("Phân bố nhãn Attack:\n", attack_counts.to_string())
    print(f"Giá trị thiếu trên mẫu={missing_total:,}; giá trị vô cực trên mẫu={inf_total:,}")
    print(f"Số cặp đặc trưng có |r| > 0.9: {len(high_corr)}")
    print(high_corr.to_string(index=False))


def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    TABLES_DIR.mkdir(parents=True, exist_ok=True)
    FIGS_DIR.mkdir(parents=True, exist_ok=True)
    run_dataset()


if __name__ == "__main__":
    main()
