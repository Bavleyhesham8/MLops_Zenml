from zenml import pipeline
from steps.ingestdata import ingest_data
from steps.clean_data import clean_data
from steps.model_train import train_model
from steps.evaluate_model import evaluate_model


@pipeline(enable_cache=False)
def training_pipline(data_path: str):
    df = ingest_data(data_path)
    xtrain, xtest, ytrain, ytest = clean_data(df)
    model = train_model(xtrain, xtest, ytrain, ytest)
    metrics = evaluate_model(model, xtest, ytest)
    return metrics

    