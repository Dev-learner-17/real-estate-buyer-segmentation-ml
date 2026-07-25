"""
ml/registry.py
==============
MLflow Model Registry Helper Functions

Provides simplified access to MLflow's Model Registry for promoting,
archiving, and rolling back models in a production environment.
"""

import os
from pathlib import Path
import mlflow
from mlflow.tracking import MlflowClient

ROOT = Path(__file__).resolve().parent.parent.parent
_mlruns_db = ROOT / "data_after_running" / "mlflow.db"

os.environ["MLFLOW_ALLOW_FILE_STORE"] = "true"
MLFLOW_TRACKING_URI = f"sqlite:///{_mlruns_db}"
mlflow.set_tracking_uri(MLFLOW_TRACKING_URI)
client = MlflowClient()


def get_latest_model_version(model_name: str, stage: str = "Production") -> int | None:
    """Get the version number of the latest model in a specific stage."""
    try:
        latest_versions = client.get_latest_versions(name=model_name, stages=[stage])
        if not latest_versions:
            return None
        return int(latest_versions[0].version)
    except Exception as e:
        print(f"Error fetching version for {model_name} in {stage}: {e}")
        return None


def promote_to_production(model_name: str, version: int) -> bool:
    """
    Transition a specific model version to Production stage.
    Automatically archives existing Production models.
    """
    try:
        client.transition_model_version_stage(
            name=model_name, version=version, stage="Production", archive_existing_versions=True
        )
        print(f"Successfully promoted {model_name} v{version} to Production.")
        return True
    except Exception as e:
        print(f"Failed to promote {model_name} v{version}: {e}")
        return False


def archive_current_model(model_name: str) -> bool:
    """Archive the current Production model."""
    version = get_latest_model_version(model_name, stage="Production")
    if not version:
        print(f"No Production model found for {model_name}.")
        return False

    try:
        client.transition_model_version_stage(name=model_name, version=version, stage="Archived")
        print(f"Archived {model_name} v{version}.")
        return True
    except Exception as e:
        print(f"Failed to archive {model_name} v{version}: {e}")
        return False


def rollback_model(model_name: str) -> bool:
    """
    Rollback to the most recent Archived version by promoting it to Production,
    and archiving the current Production model.
    """
    current_prod_v = get_latest_model_version(model_name, stage="Production")
    if not current_prod_v:
        print(f"No active Production model to rollback for {model_name}.")
        return False

    try:
        # Find the highest version in Archived state
        archived_versions = client.get_latest_versions(name=model_name, stages=["Archived"])
        if not archived_versions:
            print(f"No archived versions to rollback to for {model_name}.")
            return False

        target_version = int(archived_versions[0].version)

        print(f"Rolling back {model_name} from v{current_prod_v} to v{target_version}...")

        # Promote archived to Production (this automatically archives current_prod_v)
        return promote_to_production(model_name, target_version)

    except Exception as e:
        print(f"Failed during rollback for {model_name}: {e}")
        return False


def register_new_model(run_id: str, model_name: str, artifact_path: str = "model") -> int | None:
    """Register a model from a specific run_id and return its new version number."""
    try:
        model_uri = f"runs:/{run_id}/{artifact_path}"
        result = mlflow.register_model(model_uri, model_name)
        print(f"Registered {model_name} v{result.version}")
        return int(result.version)
    except Exception as e:
        print(f"Failed to register model {model_name}: {e}")
        return None


def evaluate_and_promote(
    model_name: str,
    candidate_run_id: str,
    candidate_metric_val: float,
    metric_name: str,
    threshold: float = 0.002,
) -> bool:
    """
    Champion-Challenger logic: evaluate candidate against current Production model.
    Only promotes if candidate metric improves by at least the threshold.
    """
    cand_version = register_new_model(candidate_run_id, model_name)
    if not cand_version:
        return False

    # Model B is strictly Experimental
    if "Model B" in model_name or "Premium Listing Detector" in model_name:
        print(f"Model B ({model_name}) is strictly Experimental. Moving to Staging.")
        client.transition_model_version_stage(
            name=model_name, version=cand_version, stage="Staging"
        )
        return False

    prod_version = get_latest_model_version(model_name, "Production")
    if not prod_version:
        print(f"No existing Production model for {model_name}. Promoting automatically.")
        return promote_to_production(model_name, cand_version)

    # Fetch Prod metric
    try:
        prod_run_id = client.get_model_version(model_name, str(prod_version)).run_id
        if prod_run_id:
            prod_run = client.get_run(str(prod_run_id))
            prod_metric_val = prod_run.data.metrics.get(metric_name)
        else:
            prod_metric_val = None
        if prod_metric_val is None:
            # Fallback if metric not logged
            prod_metric_val = -float("inf")
    except Exception as e:
        print(f"Could not fetch metrics for Prod run: {e}")
        prod_metric_val = -float("inf")

    print(f"Champion-Challenger Evaluation for {model_name}:")
    print(f"  Candidate {metric_name}: {candidate_metric_val:.4f}")
    print(f"  Prod {metric_name}: {prod_metric_val:.4f} (Threshold: +{threshold})")

    if candidate_metric_val > prod_metric_val + threshold:
        print("Candidate beats Production! Promoting.")
        return promote_to_production(model_name, cand_version)
    else:
        print("Candidate rejected (not enough improvement). Archiving.")
        client.transition_model_version_stage(
            name=model_name, version=cand_version, stage="Archived"
        )
        return False
