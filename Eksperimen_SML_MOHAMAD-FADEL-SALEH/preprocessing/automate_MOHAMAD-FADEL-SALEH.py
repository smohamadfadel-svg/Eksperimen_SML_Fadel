"""Preprocessing otomatis dataset Breast Cancer (konversi dari notebook eksperimen)."""
from pathlib import Path

import joblib
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

BASE_DIR = Path(__file__).resolve().parent
RAW_PATH = BASE_DIR.parent / "breast_cancer_raw" / "breast_cancer_raw.csv"
OUTPUT_DIR = BASE_DIR / "breast_cancer_preprocessing"
TARGET = "target"


def load_data(path: Path = RAW_PATH) -> pd.DataFrame:
    return pd.read_csv(path)


def clean_data(df: pd.DataFrame) -> pd.DataFrame:
    """Hapus duplikat dan baris tanpa label."""
    return df.drop_duplicates().dropna(subset=[TARGET]).reset_index(drop=True)


def preprocess(raw_path: Path = RAW_PATH, output_dir: Path = OUTPUT_DIR):
    """Jalankan pipeline dan kembalikan X_train, X_test, y_train, y_test."""
    df = clean_data(load_data(raw_path))
    X, y = df.drop(columns=TARGET), df[TARGET].astype(int)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    # Semua statistik dihitung dari data latih agar tidak terjadi data leakage.
    median = X_train.median()
    X_train, X_test = X_train.fillna(median), X_test.fillna(median)
    q1, q3 = X_train.quantile(0.25), X_train.quantile(0.75)
    lower, upper = q1 - 1.5 * (q3 - q1), q3 + 1.5 * (q3 - q1)
    X_train = X_train.clip(lower, upper, axis=1)
    X_test = X_test.clip(lower, upper, axis=1)

    scaler = StandardScaler()
    X_train = pd.DataFrame(scaler.fit_transform(X_train), columns=X.columns)
    X_test = pd.DataFrame(scaler.transform(X_test), columns=X.columns)
    y_train, y_test = y_train.reset_index(drop=True), y_test.reset_index(drop=True)

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    X_train.assign(target=y_train).to_csv(output_dir / "train.csv", index=False)
    X_test.assign(target=y_test).to_csv(output_dir / "test.csv", index=False)
    joblib.dump(
        {"median": median, "lower": lower, "upper": upper, "scaler": scaler},
        output_dir / "preprocessor.joblib",
    )
    return X_train, X_test, y_train, y_test


if __name__ == "__main__":
    X_train, X_test, _, _ = preprocess()
    print(f"Selesai. Train: {X_train.shape}, Test: {X_test.shape} -> {OUTPUT_DIR}")
