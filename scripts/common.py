"""
scripts/common.py — hàm dùng chung cho toàn bộ pipeline REPP-NIDS.

Bản nháp (Tuần 1-2, Giai đoạn 0) — B viết để có cái chạy EDA ngay.
A review lại và bổ sung phần preprocessing (impute/scale/encode) ở Giai đoạn 1.
"""

from pathlib import Path
from typing import Sequence

import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import LabelEncoder, MinMaxScaler
from sklearn.pipeline import Pipeline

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


def make_preprocessor() -> Pipeline:
    """Tạo pipeline impute median rồi Min-Max scale cho các đặc trưng.

    Chỉ fit trên tập train; dùng cùng đối tượng đã fit để transform val/test.
    Giá trị +/-inf được xem như missing trước khi impute. Cột toàn missing
    lúc fit được giữ lại và impute thành 0 (median không xác định).
    """
    return Pipeline([
        ("imputer", SimpleImputer(strategy="median", keep_empty_features=True)),
        ("scaler", MinMaxScaler()),
    ])


def prepare_features(
    df: pd.DataFrame,
    *,
    preprocessor: Pipeline | None = None,
    fit: bool = False,
    columns: Sequence[str] | None = None,
) -> tuple[pd.DataFrame, Pipeline]:
    """Tiền xử lý feature; trả DataFrame đã scale và pipeline đã dùng.

    Truyền ``fit=True`` chỉ với train. Với val/test, truyền pipeline train
    đã fit và để ``fit=False`` nhằm tránh rò rỉ thống kê giữa các tập.
    """
    cols = list(columns) if columns is not None else feature_columns(df)
    if not cols:
        raise ValueError("Không tìm thấy cột đặc trưng để tiền xử lý.")
    missing = [col for col in cols if col not in df.columns]
    if missing:
        raise ValueError(f"Thiếu cột đặc trưng: {missing}")
    x = df.loc[:, cols].replace([np.inf, -np.inf], np.nan)
    if not all(pd.api.types.is_numeric_dtype(dtype) for dtype in x.dtypes):
        raise TypeError("Tất cả cột đặc trưng phải có kiểu numeric.")
    if preprocessor is None:
        if not fit:
            raise ValueError("Cần preprocessor đã fit hoặc đặt fit=True.")
        preprocessor = make_preprocessor()
    values = preprocessor.fit_transform(x) if fit else preprocessor.transform(x)
    return pd.DataFrame(values, columns=cols, index=df.index), preprocessor


def fit_attack_encoder(labels: pd.Series) -> LabelEncoder:
    """Fit LabelEncoder trên nhãn Attack của train."""
    if labels.isna().any():
        raise ValueError("Nhãn Attack chứa giá trị thiếu.")
    return LabelEncoder().fit(labels.astype(str))


def encode_attack_labels(labels: pd.Series, encoder: LabelEncoder) -> pd.Series:
    """Mã hóa nhãn Attack bằng encoder đã fit trên train."""
    if labels.isna().any():
        raise ValueError("Nhãn Attack chứa giá trị thiếu.")
    encoded = encoder.transform(labels.astype(str))
    return pd.Series(encoded, index=labels.index, name=labels.name, dtype="int32")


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
