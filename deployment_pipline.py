from piplines.deployment_pipline import (
    con_deplotment, infrance_pipline, start_deployed_service_if_needed
)
from typing import cast
import os

import click
from zenml.integrations.mlflow.services import MLFlowDeploymentService
from rich import print
from zenml.integrations.mlflow.mlflow_utils import get_tracking_uri
from zenml.integrations.mlflow.model_deployers.mlflow_model_deployer import (
    MLFlowModelDeployer,
)
import mlflow

DEPLOY = "deploy"
PREDICT = "predict"
DEPLOY_AND_PREDICT = "deploy_and_predict"

@click.command()
@click.option(
    "--config",
    "-c",
    type=click.Choice([DEPLOY, PREDICT, DEPLOY_AND_PREDICT]),
    default=DEPLOY_AND_PREDICT,
    help="Optionally you can choose to only run the deployment "
    "pipeline to train and deploy a model (`deploy`), or to "
    "only run a prediction against the deployed model "
    "(`predict`). By default both will be run "
    "(`deploy_and_predict`).",
)
@click.option(
    "--min-accuracy",
    default=0.002,
    help="Minimum R2 required to deploy the model",
)

def run_deployment(config: str, min_accuracy: float):
    mlflow_model_deployer_component = MLFlowModelDeployer.get_active_model_deployer()
    deploy = config == DEPLOY or config == DEPLOY_AND_PREDICT
    predict = config == PREDICT or config == DEPLOY_AND_PREDICT
    if deploy:
        con_deplotment(
            min_acc=min_accuracy,
            workers=3,
            time_out=60,
        )

    # After running the pipeline, try to find the latest MLflow run id and
    # print an exact serve command so the user doesn't need to copy placeholders.
    def _latest_run_id():
        tracking_uri = get_tracking_uri()
        if not tracking_uri:
            return None
        try:
            mlflow.set_tracking_uri(tracking_uri)
            runs = mlflow.search_runs(order_by=["attributes.start_time DESC"], max_results=1)
            if runs is None or len(runs) == 0:
                return None
            return runs.iloc[0].run_id
        except Exception:
            return None

    latest = _latest_run_id()
    if latest:
        print(
            "To serve the trained model locally run (replace <run_id> if needed):\n"
            f"  .venv\\Scripts\\python.exe -m mlflow models serve -m \"runs:/{latest}/model\" --no-conda --host 127.0.0.1 --port 1234"
        )
    if predict:
        infrance_pipline(
            pipeline_name="con_deplotment",
            pipeline_step_name="mlflow_model_deployer_step",
        )

    tracking_uri = get_tracking_uri()
    if tracking_uri:
        print("To inspect your runs in the MLflow UI, run:")
        print(f'  mlflow ui --backend-store-uri "{tracking_uri}"')
    else:
        print("MLflow tracking URI not available. Run the pipeline or check your stack configuration.")
 # fetch existing services with same pipeline name, step name and model name
    existing_services = mlflow_model_deployer_component.find_model_server(
        pipeline_name="con_deplotment",
        pipeline_step_name="mlflow_model_deployer_step",
        model_name="model",
    )

    if existing_services:
        service = cast(MLFlowDeploymentService, existing_services[0])
        if service.is_running:
            print(
                f"The MLflow prediction server is running locally as a daemon "
                f"process service and accepts inference requests at:\n"
                f"    {service.prediction_url}\n"
                f"To stop the service, run "
                f"[italic green]`zenml model-deployer models delete "
                f"{str(service.uuid)}`[/italic green]."
            )
        elif service.is_failed:
            print(
                f"The MLflow prediction server is in a failed state:\n"
                f" Last state: '{service.status.state.value}'\n"
                f" Last error: '{service.status.last_error}'"
            )
        else:
            # On Windows, don't try to auto-start the daemon service (unsupported).
            if os.name == "nt":
                print(
                    "A deployed service exists but is not running. On Windows the ZenML daemon is not supported;"
                )
                print(
                    "Start the model server manually, e.g.: mlflow models serve -m '<runs:/<run_id>/model>' --no-conda --host 127.0.0.1 --port 1234"
                )
            else:
                # Try to start the service in blocking mode on non-Windows platforms
                started = start_deployed_service_if_needed(
                    pipeline_name="con_deplotment",
                    pipeline_step_name="mlflow_model_deployer_step",
                    timeout=60,
                )
                if started and started.is_running:
                    print(f"Started deployed service; prediction URL: {started.prediction_url}")
                else:
                    print("Found a deployed service but it is not running; start it manually or inspect logs.")
    else:
        print(
            "No MLflow prediction server is currently running. The deployment "
            "pipeline must run first to train a model and deploy it. Execute "
            "the same command with the `--deploy` argument to deploy a model."
        )


if __name__ == "__main__":
    run_deployment()
