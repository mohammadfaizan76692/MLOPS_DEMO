"""Train a classifier, log everything to MLflow, register it, and promote it if it beats the champion.

Dataset: breast cancer (sklearn). target 0 = malignant, 1 = benign.

Usage:
  python src/train.py                       # uses params.yaml
  python src/train.py --c 0.1 --run-name "stronger regularization"
  python src/train.py --no-promote          # register but never move @champion
"""
import argparse
import json
import os
import subprocess
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import mlflow  # noqa: E402
import pandas as pd  # noqa: E402
import yaml  # noqa: E402
from mlflow import MlflowClient  # noqa: E402
from mlflow.exceptions import MlflowException  # noqa: E402
from mlflow.models import infer_signature  # noqa: E402
from sklearn.linear_model import LogisticRegression  # noqa: E402
from sklearn.metrics import (  # noqa: E402
    ConfusionMatrixDisplay,
    accuracy_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.pipeline import Pipeline  # noqa: E402
from sklearn.preprocessing import StandardScaler  # noqa: E402

MODEL_NAME = "cancer-model"
ALIAS = "champion"
EXPERIMENT = "breast-cancer"
TARGET = "target"
CLASS_NAMES = ["malignant", "benign"]  # target 0, target 1
# The quality gate compares this metric. ROC AUC: 1.0 = perfect, 0.5 = guessing. Higher is better.
GATE_METRIC = "roc_auc"
DVC_FILE = Path("data/raw.dvc")


def data_version() -> str:
    """The DVC hash of the raw data: proves exactly which data a model saw."""
    if DVC_FILE.exists():
        return yaml.safe_load(DVC_FILE.read_text())["outs"][0]["md5"]
    return "untracked"


def git_commit() -> str:
    try:
        return subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], text=True, stderr=subprocess.DEVNULL).strip()
    except Exception:
        return "no-git"


def confusion_plot(y_true, y_pred):
    """Rows = the truth, columns = what the model said. The diagonal = correct answers."""
    fig, ax = plt.subplots(figsize=(5, 5))
    ConfusionMatrixDisplay.from_predictions(y_true, y_pred, display_labels=CLASS_NAMES, ax=ax, colorbar=False)
    ax.set_title("Confusion matrix (test set)")
    fig.tight_layout()
    return fig


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--c", type=float, help="regularization: smaller = simpler model")
    parser.add_argument("--max-iter", type=int)
    parser.add_argument("--run-name")
    parser.add_argument("--no-promote", action="store_true")
    args = parser.parse_args()

    params = yaml.safe_load(open("params.yaml"))["train"]
    for key in ("c", "max_iter"):
        if getattr(args, key) is not None:
            params[key] = getattr(args, key)

    train = pd.read_csv("data/processed/train.csv")
    test = pd.read_csv("data/processed/test.csv")
    X_train, y_train = train.drop(columns=TARGET), train[TARGET]
    X_test, y_test = test.drop(columns=TARGET), test[TARGET]

    mlflow.set_tracking_uri(os.getenv("MLFLOW_TRACKING_URI", "http://127.0.0.1:5000"))
    mlflow.set_experiment(EXPERIMENT)

    with mlflow.start_run(run_name=args.run_name) as run:
        mlflow.log_params(params)
        mlflow.log_params({"train_rows": len(train), "test_rows": len(test)})
        mlflow.set_tags({"data_version": data_version(), "git_commit": git_commit()})

        # Pipeline = steps that always run together, saved as ONE model.
        # 1. StandardScaler: puts every feature on the same scale (mean 0, std 1).
        #    "mean area" is ~650 and "mean smoothness" is ~0.1; without scaling, big numbers dominate.
        # 2. LogisticRegression: a weighted sum of the features turned into a probability (0..1).
        model = Pipeline([
            ("scaler", StandardScaler()),
            ("clf", LogisticRegression(C=params["c"], max_iter=params["max_iter"], random_state=params["seed"])),
        ])
        model.fit(X_train, y_train)
        preds = model.predict(X_test)               # the class: 0 or 1
        proba = model.predict_proba(X_test)[:, 1]   # the probability of class 1 (benign)

        metrics = {
            "accuracy": float(accuracy_score(y_test, preds)),
            "precision": float(precision_score(y_test, preds)),
            "recall": float(recall_score(y_test, preds)),
            "f1": float(f1_score(y_test, preds)),
            "roc_auc": float(roc_auc_score(y_test, proba)),
        }
        mlflow.log_metrics(metrics)
        mlflow.log_figure(confusion_plot(y_test, preds), "confusion_matrix.png")

        info = mlflow.sklearn.log_model(
            model,
            name="model",
            registered_model_name=MODEL_NAME,
            signature=infer_signature(X_test, preds),
            input_example=X_test.head(3),
        )
        version = info.registered_model_version

    Path("metrics.json").write_text(json.dumps(metrics, indent=2))
    print(
        f"\nRun {run.info.run_id}: accuracy={metrics['accuracy']:.4f} f1={metrics['f1']:.4f} "
        f"roc_auc={metrics['roc_auc']:.4f} -> {MODEL_NAME} v{version}"
    )

    if args.no_promote:
        print("Promotion skipped (--no-promote).")
        return
    promote_if_better(version, metrics[GATE_METRIC], X_test, y_test)


def promote_if_better(version, score, X_test, y_test) -> None:
    """Quality gate: compare with the current champion on the SAME test data. Higher score wins."""
    client = MlflowClient()
    try:
        champion = client.get_model_version_by_alias(MODEL_NAME, ALIAS)
    except MlflowException:
        champion = None

    if champion is None:
        client.set_registered_model_alias(MODEL_NAME, ALIAS, version)
        print(f"No champion yet -> v{version} is now @{ALIAS}")
        return

    # Load as an sklearn model (not pyfunc) because ROC AUC needs predict_proba
    champ_model = mlflow.sklearn.load_model(f"models:/{MODEL_NAME}@{ALIAS}")
    champ_score = float(roc_auc_score(y_test, champ_model.predict_proba(X_test)[:, 1]))
    if score > champ_score:
        client.set_registered_model_alias(MODEL_NAME, ALIAS, version)
        print(f"PROMOTED: v{version} {GATE_METRIC} {score:.4f} > champion v{champion.version} {champ_score:.4f}")
    else:
        print(f"KEPT champion v{champion.version}: {GATE_METRIC} {champ_score:.4f} >= new v{version} {score:.4f}")


if __name__ == "__main__":
    main()
