import json
import os
import subprocess
import sys
from time import sleep

import numpy as np
import pandas as pd
import streamlit as st
from PIL import Image
from zenml.integrations.mlflow.model_deployers.mlflow_model_deployer import (
    MLFlowModelDeployer,
)
from zenml.integrations.mlflow.mlflow_utils import get_tracking_uri
import mlflow

st.title("Customer Satisfaction — Prediction")

st.markdown("Upload or enter product/order features and click Predict.")

# Input fields
payment_sequential = st.sidebar.slider("Payment Sequential", 0, 10, 0)
payment_installments = st.sidebar.slider("Payment Installments", 0, 48, 1)
payment_value = st.number_input("Payment Value", value=0.0)
price = st.number_input("Price", value=0.0)
freight_value = st.number_input("Freight Value", value=0.0)
product_name_length = st.number_input("Product name length", value=10)
product_description_length = st.number_input("Product Description length", value=20)
product_photos_qty = st.number_input("Product photos Quantity", value=1)
product_weight_g = st.number_input("Product weight measured in grams", value=100.0)
product_length_cm = st.number_input("Product length (CMs)", value=10.0)
product_height_cm = st.number_input("Product height (CMs)", value=5.0)
product_width_cm = st.number_input("Product width (CMs)", value=5.0)

if st.button("Predict"):
    if os.name == "nt":
        st.info("Windows detected. Checking for local MLflow model...")
        tracking_uri = get_tracking_uri()
        if tracking_uri:
            mlflow.set_tracking_uri(tracking_uri)
            runs = mlflow.search_runs(search_all_experiments=True, order_by=["attributes.start_time DESC"], max_results=1)
            if runs is None or len(runs) == 0:
                st.warning("No model found. Running deployment pipeline now...")
                subprocess.run([sys.executable, "deployment_pipline.py", "--config", "deploy"], check=False)
                runs = mlflow.search_runs(search_all_experiments=True, order_by=["attributes.start_time DESC"], max_results=1)

            if runs is not None and len(runs) > 0:
                latest_run = runs.iloc[0].run_id
                model_uri = f"runs:/{latest_run}/model"
                st.info(f"Loading model {model_uri}...")
                pyfunc_model = mlflow.pyfunc.load_model(model_uri)
                df = pd.DataFrame(
                    {
                        "payment_sequential": [payment_sequential],
                        "payment_installments": [payment_installments],
                        "payment_value": [payment_value],
                        "price": [price],
                        "freight_value": [freight_value],
                        "product_name_lenght": [product_name_length],
                        "product_description_lenght": [product_description_length],
                        "product_photos_qty": [product_photos_qty],
                        "product_weight_g": [product_weight_g],
                        "product_length_cm": [product_length_cm],
                        "product_height_cm": [product_height_cm],
                        "product_width_cm": [product_width_cm],
                    }
                )
                try:
                    pred = pyfunc_model.predict(df)
                    st.success(f"Prediction: {pred}")
                except Exception as e:
                    st.error(f"Local model prediction failed: {e}")
            else:
                st.error("Still no model found after running deployment pipeline.")
        else:
            st.error("MLflow tracking URI not available. Run pipeline or check stack.")
    else:
        # locate a running MLflow model server via ZenML model deployer
        deployer = MLFlowModelDeployer.get_active_model_deployer()
        services = deployer.find_model_server(
            pipeline_name="con_deplotment",
            pipeline_step_name="mlflow_model_deployer_step",
            model_name="model",
            running=True,
        )

        if not services:
            st.warning("No running model service found. Running deployment pipeline now...")
            # run the deployment CLI (runs in current python env)
            subprocess.run([sys.executable, "deployment_pipline.py", "--config", "deploy"], check=False)
            st.info("Deployment command executed; waiting briefly for service to start...")
            sleep(5)
            services = deployer.find_model_server(
                pipeline_name="con_deplotment",
                pipeline_step_name="mlflow_model_deployer_step",
                model_name="model",
                running=True,
            )

        if services:
            service = services[0]
            try:
                service.start(timeout=10)
            except Exception:
                pass

            df = pd.DataFrame(
                {
                    "payment_sequential": [payment_sequential],
                    "payment_installments": [payment_installments],
                    "payment_value": [payment_value],
                    "price": [price],
                    "freight_value": [freight_value],
                    "product_name_lenght": [product_name_length],
                    "product_description_lenght": [product_description_length],
                    "product_photos_qty": [product_photos_qty],
                    "product_weight_g": [product_weight_g],
                    "product_length_cm": [product_length_cm],
                    "product_height_cm": [product_height_cm],
                    "product_width_cm": [product_width_cm],
                }
            )
            json_list = json.loads(json.dumps(list(df.T.to_dict().values())))
            data = np.array(json_list)
            try:
                pred = service.predict(data)
                st.success(f"Prediction: {pred}")
            except Exception as e:
                st.error(f"Prediction failed: {e}")
        else:
            st.error("Failed to start or find model service.")

if st.button("Open MLflow UI"):
    st.write("Run the following command locally to open MLflow UI:")
    tracking_uri = get_tracking_uri()
    st.code(f'{sys.executable} -m mlflow ui --backend-store-uri "{tracking_uri}" --host 127.0.0.1 --port 5000')
