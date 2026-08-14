import logging
import pandas as pd
from zenml import step
from src.model_dev import linearregressionmodel
from sklearn.base import RegressorMixin
import mlflow
from zenml.client import Client
exp_tacker=Client().active_stack.experiment_tracker
@step(experiment_tracker=exp_tacker.name)
def train_model(
    xtrain:pd.DataFrame,
    xtest:pd.DataFrame,
    ytrain:pd.DataFrame,
    ytest:pd.DataFrame,
)->RegressorMixin:
    try:
        mlflow.sklearn.autolog()
        model = linearregressionmodel().train(xtrain,ytrain)
        return model
    except Exception as e:
        logging.error(f"error in training model: {e}")
        raise e
