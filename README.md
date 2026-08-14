# End-to-End MLOps Pipeline: Customer Satisfaction Prediction

![ZenML](https://img.shields.io/badge/ZenML-0.20+-blue?style=for-the-badge&logo=zenml)
![MLflow](https://img.shields.io/badge/MLflow-2.0+-blue?style=for-the-badge&logo=mlflow)
![Streamlit](https://img.shields.io/badge/Streamlit-1.20+-red?style=for-the-badge&logo=streamlit)
![Scikit-Learn](https://img.shields.io/badge/Scikit--Learn-1.2+-orange?style=for-the-badge&logo=scikit-learn)

Welcome to my first complete MLOps project! The primary goal of this repository is to demonstrate a robust, production-ready **Machine Learning Operations (MLOps) pipeline** rather than focusing on achieving state-of-the-art model accuracy. 

While the underlying model's predictive performance is currently basic, the architecture wrapping it is highly scalable, trackable, and reproducible. This project establishes a solid foundation for continuous integration, continuous deployment (CI/CD), and model serving.

## 🎯 Project Overview

**Problem Statement:** Predict the customer satisfaction review score for an e-commerce order based on features like order status, price, payment, and product dimensions. We use the [Brazilian E-Commerce Public Dataset by Olist](https://www.kaggle.com/datasets/olistbr/brazilian-ecommerce).

**MLOps Focus:** 
Instead of just training a model in a Jupyter Notebook, this project builds an automated end-to-end pipeline that continuously processes data, trains a model, tracks experiments, evaluates performance, and deploys the model to a serving layer for real-time predictions via a web application.

## 🛠️ Technology Stack

- **[ZenML](https://zenml.io/):** Used as the core orchestrator to build, manage, and run the machine learning pipelines.
- **[MLflow](https://mlflow.org/):** Integrated for experiment tracking (logging parameters, metrics, and models) and model deployment/registry.
- **[Streamlit](https://streamlit.io/):** Used to build an interactive, real-time web application that consumes the deployed model for predictions.
- **Scikit-Learn & Pandas:** Used for data manipulation and the underlying machine learning model training.

## 🔄 Pipeline Architecture

The workflow consists of a continuous deployment pipeline (`deployment_pipline.py`) which orchestrates the following steps:

1. **`ingest_data`**: Ingests raw CSV data and converts it into a pandas DataFrame.
2. **`clean_data`**: Cleans the data, handles missing values, and splits it into training and testing sets.
3. **`train_model`**: Trains a Scikit-Learn model and utilizes MLflow autologging to capture hyperparameters.
4. **`evaluate_model`**: Calculates metrics (MSE, RMSE, R2 Score) and logs them into the MLflow artifact store.
5. **`deployment_trigger`**: A conditional step that checks if the model's R2 score meets a minimum threshold before allowing deployment.
6. **`mlflow_model_deployer_step`**: If the threshold is met, the model is safely registered and deployed as a prediction service via MLflow. *(Note: On Windows, the pipeline intelligently falls back to logging the model directly for local Streamlit consumption).*

## 🚀 How to Run the Project Locally

Follow these steps to run the complete MLOps pipeline and test the Streamlit application on your local machine.

### 1. Clone the repository and setup the environment
```bash
git clone <your-repo-url>
cd MLops_Zenml

# Create and activate a virtual environment
python -m venv .venv
# On Windows:
.\.venv\Scripts\activate
# On Linux/Mac:
source .venv/bin/activate

# Install dependencies
pip install -r requirements.txt
```

### 2. Configure the ZenML Stack (If not already configured)
You need to set up a ZenML stack with MLflow as the experiment tracker and model deployer:
```bash
zenml integration install mlflow -y
zenml experiment-tracker register mlflow_tracker --flavor=mlflow
zenml model-deployer register mlflow --flavor=mlflow
zenml stack register mlflow_stack -a default -o default -d mlflow -e mlflow_tracker --set
```

### 3. Run the Deployment Pipeline
Execute the pipeline to ingest data, train the model, log experiments, and deploy:
```bash
python deployment_pipline.py --config deploy
```

### 4. Launch the Streamlit App
Start the interactive web interface to test the deployed model:
```bash
streamlit run streamlit_app.py
```

### 5. Inspect MLflow UI (Optional)
To view the logged experiments, parameters, and metrics:
```bash
# The exact URI will be provided at the end of the pipeline run or via the Streamlit app button.
mlflow ui --backend-store-uri "sqlite:///path/to/mlflow.db" --host 127.0.0.1 --port 5000
```

## 📝 Conclusion

This project serves as a practical implementation of MLOps principles. By abstracting the pipeline steps using ZenML and MLflow, transitioning from a basic model to a highly accurate, complex model in the future will require minimal changes to the infrastructure.
