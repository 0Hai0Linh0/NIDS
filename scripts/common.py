"""
scripts/common.py — hàm dùng chung cho toàn bộ pipeline REPP-NIDS.

Bản nháp (Tuần 1-2, Giai đoạn 0) — B viết để có cái chạy EDA ngay.
A review lại và bổ sung phần preprocessing (impute/scale/encode) ở Giai đoạn 1.
"""

from pathlib import Path
import pandas as pd

# Thư mục data/ nằm cạnh scripts/ (xay-dung-mo-hinh/data/)
DATA_DIR = Path(__file__).resolve().parent.parent / "data"

# Tên ngắn -> tên file thật trong data/
DATASET_FILES = {
    "unsw": "NF-UNSW-NB15-v3-final.csv",
    "botiot": "NF-BoT-IoT-v3-final.csv",
    "toniot": "dedup.parquet",
}

# 48 cột đặc trưng numeric dùng chung cho cả 3 bộ (thứ tự giống hệt nhau,
# đã kiểm chứng trong KE_HOACH_XAY_DUNG_MO_HINH.md mục 0.3)
LABEL_COL = "Label"       # nhị phân: 0 = benign, 1 = attack
ATTACK_COL = "Attack"     # đa lớp: tên loại tấn công (hoặc "Benign")


def _read_raw(path: Path) -> pd.DataFrame:
    if path.suffix == ".parquet":
        return pd.read_parquet(path)
    if path.suffix == ".csv":
        return pd.read_csv(path)
    raise ValueError(f"Không hỗ trợ định dạng file: {path.suffix}")


def load_dataset(
    name: str,
    nrows: int | None = None,
    sample_frac: float | None = None,
    random_state: int = 42,
    cast_numeric: str = "float32",
) -> pd.DataFrame:
    """
    Đọc 1 trong 3 bộ dữ liệu NetFlow v3, tự nhận diện CSV/Parquet,
    ép kiểu numeric đồng nhất (parquet toàn int64, csv có vài cột float64).

    Params
    ------
    name: "unsw" | "botiot" | "toniot" (hoặc đường dẫn file trực tiếp)
    nrows: chỉ đọc n dòng đầu (CSV only, dùng để test nhanh)
    sample_frac: lấy mẫu ngẫu nhiên sau khi đọc (0 < frac <= 1)
        -> dùng cho dedup.parquet (7.5 triệu dòng) khi chỉ cần xem nhanh,
           KHÔNG thay thế cho bước Adaptive Stratified Sampling chính thức
           ở Giai đoạn 1.
    cast_numeric: kiểu ép cho toàn bộ cột numeric (mặc định float32 để tiết
        kiệm RAM khi làm việc với dedup.parquet)

    Returns
    -------
    DataFrame đã chuẩn hoá dtype, cột numeric cùng kiểu giữa 3 bộ dữ liệu.
    """
    path = DATASET_FILES.get(name)
    path = DATA_DIR / path if path else Path(name)
    if not path.exists():
        raise FileNotFoundError(f"Không tìm thấy file: {path}")

    if path.suffix == ".csv" and nrows is not None:
        df = pd.read_csv(path, nrows=nrows)
    else:
        df = _read_raw(path)

    if sample_frac is not None:
        df = df.sample(frac=sample_frac, random_state=random_state).reset_index(drop=True)

    # Ép kiểu numeric đồng nhất (loại Label ra, giữ int cho dễ đọc; Attack giữ string)
    numeric_cols = [c for c in df.columns if c not in (LABEL_COL, ATTACK_COL)]
    df[numeric_cols] = df[numeric_cols].astype(cast_numeric)
    if LABEL_COL in df.columns:
        df[LABEL_COL] = df[LABEL_COL].astype("int8")
    if ATTACK_COL in df.columns:
        df[ATTACK_COL] = df[ATTACK_COL].astype("category")

    return df


def feature_columns(df: pd.DataFrame) -> list[str]:
    """Trả về danh sách 48 cột đặc trưng (loại Label, Attack)."""
    return [c for c in df.columns if c not in (LABEL_COL, ATTACK_COL)]


def basic_quality_report(df: pd.DataFrame) -> pd.DataFrame:
    """Bảng nhanh: % missing, % inf, dtype, min/max cho từng cột numeric.
    Dùng trong notebook 01_eda.ipynb."""
    import numpy as np

    cols = feature_columns(df)
    rows = []
    for c in cols:
        s = df[c]
        n_missing = s.isna().sum()
        n_inf = np.isinf(s.to_numpy(dtype="float64", na_value=0)).sum()
        rows.append(
            {
                "column": c,
                "dtype": str(s.dtype),
                "missing_pct": round(100 * n_missing / len(s), 4),
                "inf_count": int(n_inf),
                "min": s.min(),
                "max": s.max(),
            }
        )
    return pd.DataFrame(rows)


if __name__ == "__main__":
    # Smoke test nhanh: đọc 1000 dòng đầu mỗi bộ CSV, full schema cho parquet
    for name in ["unsw", "botiot"]:
        d = load_dataset(name, nrows=1000)
        print(name, d.shape, d[LABEL_COL].value_counts().to_dict())
