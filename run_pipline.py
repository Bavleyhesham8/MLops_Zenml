from piplines.training_pipline import training_pipline
from zenml.client import Client
from zenml.integrations.mlflow.mlflow_utils import get_tracking_uri
if __name__ == "__main__":
    
    print(Client().active_stack.experiment_tracker.get_tracking_uri())
    training_pipline(data_path=r"D:\MLops_Zenml\data\olist_customers_dataset.csv")



