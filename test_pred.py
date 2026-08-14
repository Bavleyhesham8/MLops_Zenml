import pandas as pd
import mlflow
from zenml.integrations.mlflow.mlflow_utils import get_tracking_uri

tracking_uri = get_tracking_uri()
mlflow.set_tracking_uri(tracking_uri)
runs = mlflow.search_runs(search_all_experiments=True, order_by=["attributes.start_time DESC"], max_results=1)
latest_run = runs.iloc[0].run_id
model_uri = f"runs:/{latest_run}/model"
print(f"Loading model {model_uri}...")
pyfunc_model = mlflow.pyfunc.load_model(model_uri)

df = pd.DataFrame(
    {
        "payment_sequential": [0],
        "payment_installments": [1],
        "payment_value": [0.0],
        "price": [0.0],
        "freight_value": [0.0],
        "product_name_lenght": [10],
        "product_description_lenght": [20],
        "product_photos_qty": [1],
        "product_weight_g": [100.0],
        "product_length_cm": [10.0],
        "product_height_cm": [5.0],
        "product_width_cm": [5.0],
    }
)
try:
    pred = pyfunc_model.predict(df)
    print(f"Prediction: {pred}")
except Exception as e:
    import traceback
    traceback.print_exc()
