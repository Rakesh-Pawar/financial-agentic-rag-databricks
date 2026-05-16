"""
src/utils/mlflow_utils.py
─────────────────────────
MLflow helpers for consistent experiment tracking, model registration,
alias management, and transition across all pipeline notebooks.
"""

from __future__ import annotations

import os
import json
from typing import Any

import mlflow
from mlflow import MlflowClient
from mlflow.entities.model_registry import ModelVersion


# ─────────────────────────────────────────────────────────────────────────────
# Experiment helpers
# ─────────────────────────────────────────────────────────────────────────────

def get_or_create_experiment(experiment_path: str) -> str:
    """
    Return the experiment ID for the given path.
    Creates the experiment if it doesn't exist.
    """
    client = MlflowClient()
    experiment = client.get_experiment_by_name(experiment_path)
    if experiment:
        return experiment.experiment_id
    return client.create_experiment(experiment_path)


def log_pipeline_run(
    experiment_path: str,
    run_name: str,
    params: dict[str, Any] | None = None,
    metrics: dict[str, float] | None = None,
    tags: dict[str, str] | None = None,
    artifacts: dict[str, str] | None = None,
) -> str:
    """
    Convenience wrapper for logging a pipeline run.

    Args:
        experiment_path : MLflow experiment path, e.g. '/Shared/financial_rag/ingestion'
        run_name        : Human-readable run name
        params          : dict of parameter name → value
        metrics         : dict of metric name → float value
        tags            : dict of tag name → string value
        artifacts       : dict of local_path → artifact_path_in_mlflow

    Returns:
        run_id (str)
    """
    mlflow.set_experiment(experiment_path)

    with mlflow.start_run(run_name=run_name) as run:
        if params:
            for k, v in params.items():
                mlflow.log_param(k, v)
        if metrics:
            mlflow.log_metrics(metrics)
        if tags:
            mlflow.set_tags(tags)
        if artifacts:
            for local_path, artifact_dir in artifacts.items():
                mlflow.log_artifact(local_path, artifact_dir)

        return run.info.run_id


# ─────────────────────────────────────────────────────────────────────────────
# Model registry helpers
# ─────────────────────────────────────────────────────────────────────────────

def get_latest_model_version(model_name: str) -> ModelVersion:
    """Return the most recently created version of a registered model."""
    client   = MlflowClient()
    versions = client.search_model_versions(f"name='{model_name}'")
    if not versions:
        raise ValueError(f"No versions found for model '{model_name}'")
    return sorted(versions, key=lambda v: int(v.version), reverse=True)[0]


def get_champion_version(model_name: str) -> ModelVersion | None:
    """Return the model version tagged with alias 'champion', or None."""
    try:
        return MlflowClient().get_model_version_by_alias(model_name, "champion")
    except Exception:
        return None


def promote_to_champion(
    model_name: str,
    version: str | None = None,
    min_metrics: dict[str, float] | None = None,
    eval_run_id: str | None = None,
) -> bool:
    """
    Promote a model version to the 'champion' alias.
    Optionally validates that eval metrics in an MLflow run meet thresholds.

    Args:
        model_name  : Fully-qualified UC model name
        version     : Version number to promote; latest if None
        min_metrics : e.g. {'mean_faithfulness': 0.75, 'mean_answer_relevance': 0.70}
        eval_run_id : MLflow run containing the evaluation metrics

    Returns:
        True if promoted, False if thresholds not met.
    """
    client = MlflowClient()

    if version is None:
        version = get_latest_model_version(model_name).version

    # ── Threshold check ───────────────────────────────────────────────────────
    if min_metrics and eval_run_id:
        run_data = client.get_run(eval_run_id).data.metrics
        for metric, threshold in min_metrics.items():
            actual = run_data.get(metric)
            if actual is None:
                print(f"  ⚠️  Metric '{metric}' not found in run {eval_run_id}")
                return False
            if actual < threshold:
                print(f"  ❌ {metric}={actual:.4f} < threshold {threshold}")
                return False
            print(f"  ✅ {metric}={actual:.4f} >= threshold {threshold}")

    # ── Promote ───────────────────────────────────────────────────────────────
    client.set_registered_model_alias(model_name, "champion", version)
    client.set_model_version_tag(model_name, version, "alias",   "champion")
    client.set_model_version_tag(model_name, version, "promoted_by", "automated_pipeline")

    print(f"✅ {model_name} v{version} → alias 'champion'")
    return True


def archive_old_versions(model_name: str, keep_last: int = 3):
    """
    Tag old model versions as 'archived' (no deletion — UC handles retention).
    Keeps the `keep_last` most-recent versions unarchived.
    """
    client   = MlflowClient()
    versions = sorted(
        client.search_model_versions(f"name='{model_name}'"),
        key=lambda v: int(v.version),
        reverse=True,
    )
    for v in versions[keep_last:]:
        client.set_model_version_tag(model_name, v.version, "status", "archived")
    print(f"ℹ️  Archived {max(0, len(versions) - keep_last)} old versions of {model_name}")


# ─────────────────────────────────────────────────────────────────────────────
# Evaluation helpers
# ─────────────────────────────────────────────────────────────────────────────

def compare_runs(
    experiment_path: str,
    metric_key: str = "mean_faithfulness",
    top_n: int = 5,
) -> "pd.DataFrame":
    """
    Return the top N runs from an experiment ranked by `metric_key`.
    Useful for comparing pipeline iterations in a notebook.
    """
    import pandas as pd

    client      = MlflowClient()
    exp_id      = get_or_create_experiment(experiment_path)
    runs        = client.search_runs(
        experiment_ids=[exp_id],
        filter_string="",
        order_by=[f"metrics.{metric_key} DESC"],
        max_results=top_n,
    )
    rows = []
    for r in runs:
        rows.append({
            "run_id":   r.info.run_id,
            "run_name": r.info.run_name,
            **{k: v for k, v in r.data.metrics.items()},
            **{f"p_{k}": v for k, v in r.data.params.items()},
        })
    return pd.DataFrame(rows)


def print_model_summary(model_name: str):
    """Print a summary of all versions, aliases, and tags for a registered model."""
    client   = MlflowClient()
    versions = client.search_model_versions(f"name='{model_name}'")
    champion = get_champion_version(model_name)

    print(f"\n── Model: {model_name} ──────────────────────────────────────")
    print(f"  Total versions: {len(versions)}")
    print(f"  Champion:       v{champion.version if champion else 'None'}")
    print()
    for v in sorted(versions, key=lambda x: int(x.version), reverse=True):
        tags    = v.tags or {}
        alias   = "← champion" if champion and v.version == champion.version else ""
        print(f"  v{v.version:>4}  status={v.status:<12}  "
              f"tags={json.dumps(tags)[:50]}  {alias}")
