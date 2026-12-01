"""Download the current @champion model from MLflow into build/ so Docker can bake it into the image.

Baking the model into the image makes each image immutable: image tag v3 always serves model v3.
"""
import json
import os
import shutil
from datetime import datetime, timezone
from pathlib import Path

import mlflow
from mlflow import MlflowClient

# Must be the SAME name as MODEL_NAME in train.py
MODEL_NAME = "cancer-model"
ALIAS = "champion"
BUILD = Path("build")


def main() -> None:
    mlflow.set_tracking_uri(os.getenv("MLFLOW_TRACKING_URI", "http://127.0.0.1:5000"))
    client = MlflowClient()
    mv = client.get_model_version_by_alias(MODEL_NAME, ALIAS)
    run = client.get_run(mv.run_id)

    shutil.rmtree(BUILD, ignore_errors=True)
    BUILD.mkdir()
    mlflow.artifacts.download_artifacts(artifact_uri=f"models:/{MODEL_NAME}/{mv.version}", dst_path=str(BUILD / "model"))

    info = {
        "model_name": MODEL_NAME,
        "model_version": mv.version,
        "run_id": mv.run_id,
        # Scores of this model on the test set (logged by train.py)
        "roc_auc": run.data.metrics.get("roc_auc"),
        "accuracy": run.data.metrics.get("accuracy"),
        "f1": run.data.metrics.get("f1"),
        "data_version": run.data.tags.get("data_version"),
        "git_commit": run.data.tags.get("git_commit"),
        "exported_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    }
    (BUILD / "model_info.json").write_text(json.dumps(info, indent=2))
    print(f"Exported {MODEL_NAME} v{mv.version} (@{ALIAS}) to {BUILD}/model")


if __name__ == "__main__":
    main()
