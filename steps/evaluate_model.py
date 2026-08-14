import logging
import pandas as pd
from zenml import step
from src.eval import mse,r2,rmse
from sklearn.base import RegressorMixin
from typing import Tuple
from typing_extensions import Annotated
import mlflow
from zenml.client import Client
exp_tacker=Client().active_stack.experiment_tracker
@step(experiment_tracker=exp_tacker.name)
def evaluate_model(
  model:RegressorMixin,
  xtest:pd.DataFrame,
  ytest:pd.DataFrame,
)->Tuple[float, float, float]:
    try:
        pred=model.predict(xtest)
        msescore=mse()
        msesc = float(msescore.eval_score(ytest,pred))
        mlflow.log_metric("mse",msesc)
        r2score = float(r2().eval_score(ytest,pred))
        mlflow.log_metric("r2",r2score)
        rmsesc = float(rmse().eval_score(ytest,pred))
        mlflow.log_metric("rmse",rmsesc)
        return msesc, r2score, rmsesc
    except Exception as e:
        logging.error(f"error eval model: {e}")
        raise e
