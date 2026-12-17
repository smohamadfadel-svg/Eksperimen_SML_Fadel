"""Kriteria Basic: training dengan MLflow autolog ke Tracking Server lokal."""
import os
from pathlib import Path

import mlflow
import pandas as pd
from sklearn.ensemble import RandomForestClassifier

DATA_DIR = Path(__file__).resolve().parent / "breast_cancer_preprocessing"


def main():
    mlflow.set_tracking_uri(os.getenv("MLFLOW_TRACKING_URI", "http://127.0.0.1:5000"))
    mlflow.set_experiment("Breast Cancer - Baseline")
    train = pd.read_csv(DATA_DIR / "train.csv")
    test = pd.read_csv(DATA_DIR / "test.csv")

    mlflow.sklearn.autolog()
    with mlflow.start_run(run_name="random_forest_autolog"):
        model = RandomForestClassifier(n_estimators=100, random_state=42)
        model.fit(train.drop(columns="target"), train["target"])
        accuracy = model.score(test.drop(columns="target"), test["target"])
        print(f"Akurasi test: {accuracy:.4f}")


if __name__ == "__main__":
    main()
