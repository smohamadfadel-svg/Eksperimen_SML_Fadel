"""Training model untuk MLflow Project (dipakai oleh CI)."""
import argparse
import os
from pathlib import Path

import mlflow
import pandas as pd
from mlflow.models import infer_signature
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, f1_score

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "breast_cancer_preprocessing"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--n_estimators", type=int, default=200)
    parser.add_argument("--max_depth", type=int, default=10)
    args = parser.parse_args()

    train = pd.read_csv(DATA_DIR / "train.csv")
    test = pd.read_csv(DATA_DIR / "test.csv")
    X_train, y_train = train.drop(columns="target"), train["target"]
    X_test, y_test = test.drop(columns="target"), test["target"]

    # `mlflow run` sudah menyiapkan run dan experiment lewat environment variable.
    if "MLFLOW_RUN_ID" not in os.environ:
        mlflow.set_experiment("Breast Cancer - CI")

    with mlflow.start_run() as run:
        model = RandomForestClassifier(n_estimators=args.n_estimators,
                                       max_depth=args.max_depth, random_state=42)
        model.fit(X_train, y_train)
        pred = model.predict(X_test)
        mlflow.log_params(vars(args))
        mlflow.log_metrics({"test_accuracy": accuracy_score(y_test, pred),
                            "test_f1": f1_score(y_test, pred)})
        mlflow.sklearn.log_model(model, "model",
                                 signature=infer_signature(X_train, pred),
                                 input_example=X_train.head(3))
        (BASE_DIR / "run_id.txt").write_text(run.info.run_id)
        print("Run ID:", run.info.run_id)


if __name__ == "__main__":
    main()
