"""Suivi des évaluations avec MLflow (local : data/mlflow.db). Aucun serveur nécessaire pour enregistrer."""
from __future__ import annotations

import os
from numbers import Number
from pathlib import Path

from . import config

EXPERIMENT = "maintidoc-evaluation"


def _name(key: str) -> str:
    return "".join(ch if ch.isalnum() or ch in "_-./ " else "_" for ch in key.replace("@", "_at_"))


def _numbers(prefix: str, data: dict) -> dict:
    out = {}
    for k, v in data.items():
        key = f"{prefix}.{_name(str(k))}" if prefix else _name(str(k))
        if isinstance(v, dict):
            out.update(_numbers(key, v))
        elif isinstance(v, Number):
            out[key] = float(v)
    return out


def log_evaluation(meta: dict, retrieval: dict, summary: dict, files: list[Path], data_dir: Path | None = None) -> str:
    import mlflow

    data_dir = Path(data_dir or config.DATA_DIR)
    data_dir.mkdir(parents=True, exist_ok=True)
    uri = os.environ.get("MLFLOW_TRACKING_URI") or f"sqlite:///{(data_dir / 'mlflow.db').as_posix()}"
    mlflow.set_tracking_uri(uri)
    if mlflow.get_experiment_by_name(EXPERIMENT) is None:
        mlflow.create_experiment(EXPERIMENT, artifact_location=(data_dir / "mlartifacts").resolve().as_uri())
    mlflow.set_experiment(EXPERIMENT)
    with mlflow.start_run(run_name=f"{meta.get('engine')} {meta.get('date')}") as run:
        mlflow.log_params({k: str(v) for k, v in meta.items()})
        mlflow.log_metrics({**_numbers("recherche", retrieval.get("modes", {})), **_numbers("scenarios", summary)})
        for f in files:
            if Path(f).is_file():
                mlflow.log_artifact(str(f))
        return run.info.run_id
