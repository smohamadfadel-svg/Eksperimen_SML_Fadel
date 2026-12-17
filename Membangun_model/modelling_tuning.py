"""Kriteria Skilled/Advance: tuning + manual logging (lokal atau DagsHub).

Untuk DagsHub, set environment variable MLFLOW_TRACKING_URI,
MLFLOW_TRACKING_USERNAME, dan MLFLOW_TRACKING_PASSWORD.
"""
import json
import os
import tempfile
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import mlflow
import pandas as pd
from mlflow.models import infer_signature
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (ConfusionMatrixDisplay, RocCurveDisplay, accuracy_score,
                             classification_report, f1_score, log_loss,
                             precision_score, recall_score, roc_auc_score)
from sklearn.model_selection import GridSearchCV
from sklearn.utils import estimator_html_repr

DATA_DIR = Path(__file__).resolve().parent / "breast_cancer_preprocessing"


def evaluate(model, X, y, prefix, suffix=""):
    pred, proba = model.predict(X), model.predict_proba(X)
    return {
        f"{prefix}_accuracy_score{suffix}": accuracy_score(y, pred),
        f"{prefix}_precision_score{suffix}": precision_score(y, pred, average="weighted"),
        f"{prefix}_recall_score{suffix}": recall_score(y, pred, average="weighted"),
        f"{prefix}_f1_score{suffix}": f1_score(y, pred, average="weighted"),
        f"{prefix}_log_loss{suffix}": log_loss(y, proba),
        f"{prefix}_roc_auc{suffix}": roc_auc_score(y, proba[:, 1]),
        f"{prefix}_score{suffix}": model.score(X, y),
    }


def save_figure(display, path):
    display.figure_.savefig(path, bbox_inches="tight")
    plt.close(display.figure_)


def main():
    mlflow.set_tracking_uri(os.getenv("MLFLOW_TRACKING_URI", "http://127.0.0.1:5000"))
    mlflow.set_experiment("Breast Cancer - Tuning")
    train = pd.read_csv(DATA_DIR / "train.csv")
    test = pd.read_csv(DATA_DIR / "test.csv")
    X_train, y_train = train.drop(columns="target"), train["target"]
    X_test, y_test = test.drop(columns="target"), test["target"]

    search = GridSearchCV(
        RandomForestClassifier(random_state=42),
        {"n_estimators": [100, 200], "max_depth": [None, 5, 10], "min_samples_split": [2, 5]},
        cv=5, scoring="f1_weighted", n_jobs=-1,
    )

    with mlflow.start_run(run_name="random_forest_gridsearch"):
        search.fit(X_train, y_train)
        model = search.best_estimator_

        mlflow.log_params(model.get_params())
        metrics = evaluate(model, X_train, y_train, "training")
        metrics.update(evaluate(model, X_test, y_test, "test"))
        metrics["best_cv_score"] = search.best_score_
        mlflow.log_metrics(metrics)

        mlflow.sklearn.log_model(
            model, "model",
            signature=infer_signature(X_train, model.predict(X_train)),
            input_example=X_train.head(3),
        )

        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp)
            (out / "estimator.html").write_text(estimator_html_repr(model), encoding="utf-8")
            (out / "metric_info.json").write_text(json.dumps(metrics, indent=2))
            save_figure(ConfusionMatrixDisplay.from_estimator(model, X_train, y_train),
                        out / "training_confusion_matrix.png")
            # Artefak tambahan di luar autolog
            save_figure(RocCurveDisplay.from_estimator(model, X_test, y_test),
                        out / "test_roc_curve.png")
            (out / "test_classification_report.json").write_text(json.dumps(
                classification_report(y_test, model.predict(X_test), output_dict=True), indent=2))
            pd.DataFrame({"feature": X_train.columns, "importance": model.feature_importances_}) \
                .sort_values("importance", ascending=False) \
                .to_csv(out / "feature_importance.csv", index=False)
            mlflow.log_artifacts(tmp)

        print("Parameter terbaik:", search.best_params_)
        print(f"Akurasi test: {metrics['test_accuracy_score']:.4f}")


if __name__ == "__main__":
    main()
