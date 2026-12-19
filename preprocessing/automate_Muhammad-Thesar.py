"""
Automasi preprocessing dataset Heart Disease (Kriteria 1 - Skilled).

Alur identik dengan notebook `preprocessing/Eksperimen_Muhammad-Thesar.ipynb`:
1. Data loading dari `heart_disease_raw/heart.csv`
2. Preprocessing: hapus duplikat, imputasi missing values (median numerik /
   modus kategorikal), capping outlier dengan batas IQR pada fitur numerik
   kontinu, lalu encoding kategorikal (jika ada) agar seluruh fitur numerik
3. Simpan hasil ke `preprocessing/heart_disease_preprocessing/heart_clean.csv`

Scaling (StandardScaler) sengaja TIDAK dilakukan di sini agar tidak terjadi
data leakage; scaling dilakukan di dalam Pipeline pada tahap modeling.
"""

from pathlib import Path

import pandas as pd

TARGET_COL = "target"


def load_data(raw_path: Path) -> pd.DataFrame:
    """Membaca dataset mentah dari file CSV."""
    return pd.read_csv(raw_path)


def clean_and_preprocess(df: pd.DataFrame, target_col: str = TARGET_COL) -> pd.DataFrame:
    """Membersihkan dan memproses dataset sesuai alur notebook eksperimen."""
    # 1. Hapus data duplikat
    df = df.copy().drop_duplicates().reset_index(drop=True)

    num_cols = df.select_dtypes(include="number").columns.drop(target_col, errors="ignore")
    cat_cols = df.select_dtypes(exclude="number").columns.drop(target_col, errors="ignore")

    # 2. Imputasi missing values: median untuk numerik, modus untuk kategorikal
    for col in num_cols:
        if df[col].isna().any():
            df[col] = df[col].fillna(df[col].median())
    for col in cat_cols:
        if df[col].isna().any():
            df[col] = df[col].fillna(df[col].mode().iloc[0])

    # 3. Capping outlier dengan batas IQR (Q1 - 1.5*IQR, Q3 + 1.5*IQR).
    #    Hanya diterapkan pada fitur numerik kontinu (nunique > 10), karena
    #    fitur biner/diskrit (mis. fbs, cp, ca, thal) tidak memiliki outlier
    #    yang bermakna; IQR = 0 pada fitur biner justru akan menghapus nilainya.
    for col in num_cols:
        if df[col].nunique() > 10:
            q1, q3 = df[col].quantile(0.25), df[col].quantile(0.75)
            iqr = q3 - q1
            df[col] = df[col].clip(lower=q1 - 1.5 * iqr, upper=q3 + 1.5 * iqr)

    # 4. Encoding kolom kategorikal (jika ada)
    if len(cat_cols) > 0:
        df = pd.get_dummies(df, columns=list(cat_cols), drop_first=True, dtype=int)

    return df


def run_pipeline(raw_path: str, output_path: str, target_col: str = TARGET_COL) -> pd.DataFrame:
    """Menjalankan seluruh alur preprocessing dan menyimpan hasilnya."""
    df_raw = load_data(Path(raw_path))
    print(f"Dataset mentah : {df_raw.shape[0]} baris x {df_raw.shape[1]} kolom")

    df_clean = clean_and_preprocess(df_raw, target_col=target_col)

    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    df_clean.to_csv(out, index=False)
    print(f"Preprocessing selesai: {df_clean.shape} -> {out}")
    return df_clean


if __name__ == "__main__":
    base_dir = Path(__file__).resolve().parent.parent
    run_pipeline(
        raw_path=str(base_dir / "heart_disease_raw" / "heart.csv"),
        output_path=str(base_dir / "preprocessing" / "heart_disease_preprocessing" / "heart_clean.csv"),
        target_col=TARGET_COL,
    )
