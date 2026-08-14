import json

# from .utils import get_data_for_test
import os

import numpy as np
import pandas as pd
from steps.clean_data import clean_data
from steps.evaluate_model import evaluate_model
from steps.ingestdata import ingest_data
from steps.model_train import train_model
from zenml import pipeline, step
from zenml.integrations.mlflow.mlflow_utils import get_tracking_uri
from zenml.config import DockerSettings
from zenml.constants import DEFAULT_SERVICE_START_STOP_TIMEOUT
from zenml.integrations.constants import MLFLOW, TENSORFLOW
from zenml.integrations.mlflow.model_deployers.mlflow_model_deployer import (
    MLFlowModelDeployer,
)
from zenml.integrations.mlflow.services import MLFlowDeploymentService
from zenml.integrations.mlflow.steps import mlflow_model_deployer_step
from dataclasses import dataclass

docker_settings = DockerSettings(required_integrations=[MLFLOW])


@step(enable_cache=False)
def mlflow_log_model_step(model) -> str:
    import mlflow
    from mlflow import sklearn as mlflow_sklearn

    # Use the ZenML experiment tracker tracking URI so mlflow uses the same
    tracking_uri = get_tracking_uri()
    if tracking_uri:
        mlflow.set_tracking_uri(tracking_uri)

    # Ensure a run is active or start a temporary run so the model is logged
    if mlflow.active_run() is None:
        with mlflow.start_run() as r:
            mlflow_sklearn.log_model(model, "model")
            return f"runs:/{r.info.run_id}/model"
    else:
        r = mlflow.active_run()
        mlflow_sklearn.log_model(model, "model")
        return f"runs:/{r.info.run_id}/model"


@step
def deploymenttrig(acc: float, min_acc: float) -> bool:
    """Deployment decision step: return True when R2 score > min_acc."""
    return acc > min_acc


@pipeline(enable_cache=False, settings={"docker": docker_settings})
def con_deplotment(
    min_acc: float = 0.002,
    data_path: str = r"D:\MLops_Zenml\data\olist_customers_dataset.csv",
    workers:int=1,
    time_out:int=DEFAULT_SERVICE_START_STOP_TIMEOUT,

):
    df = ingest_data(data_path)
    xtrain, xtest, ytrain, ytest = clean_data(df)
    model = train_model(xtrain, xtest, ytrain, ytest)
    metrics = evaluate_model(model, xtest, ytest)
    # metrics = (mse, r2, rmse) — use r2 (index 1) as the accuracy metric
    deployment_dec = deploymenttrig(metrics[1], min_acc)  # r2 score

    # On Windows, ZenML's daemon-based model deployer is not supported; instead
    # explicitly log the model to MLflow and instruct the user to serve it.
    if os.name == "nt":
        model_run_uri = mlflow_log_model_step(model)
        # Provide a clear instruction to the user to serve the model locally
        print(
            "Windows detected: the trained model was logged to MLflow.\n"
            f"Serve it locally with e.g.:\n"
            f"  mlflow models serve -m '{model_run_uri}' --no-conda --host 127.0.0.1 --port 1234"
        )
    else:
        mlflow_model_deployer_step(
            model=model,
            deploy_decision=deployment_dec,
            workers=workers,
            timeout=time_out,
        )


def infrance_pipline(pipeline_name: str, pipeline_step_name: str):
    """Minimal inference helper: locate an existing MLflow model server and
    print its prediction URL. This mirrors the original project's CLI
    behavior without running a separate ZenML pipeline step.
    """
    deployer = MLFlowModelDeployer.get_active_model_deployer()
    services = deployer.find_model_server(
        pipeline_name=pipeline_name,
        pipeline_step_name=pipeline_step_name,
        model_name="model",
    )
    if not services:
        print("No deployed MLflow model server found. Deploy first.")
        return
    service = services[0]
    try:
        url = service.prediction_url
        print(f"MLflow prediction server URL: {url}")
    except Exception:
        print("Found service but could not determine prediction URL.")


def start_deployed_service_if_needed(pipeline_name: str, pipeline_step_name: str, timeout: int = 60):
    """Find a deployed MLflow service and start it in blocking mode if it's not running.

    Returns the service instance if running/started, otherwise None.
    """
    deployer = MLFlowModelDeployer.get_active_model_deployer()
    services = deployer.find_model_server(
        pipeline_name=pipeline_name,
        pipeline_step_name=pipeline_step_name,
        model_name="model",
    )
    if not services:
        return None
    service = services[0]
    try:
        if not service.is_running:
            try:
                service.start(timeout=timeout, blocking=True)
            except TypeError:
                service.start(timeout=timeout)
        return service
    except Exception:
        return None
