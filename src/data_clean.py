import logging
from abc import ABC,abstractmethod
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from typing import Union

class datastrategy(ABC):
    @abstractmethod
    def handle_data(self,data_path:str)->Union[pd.DataFrame,pd.Series]:
        pass

class dataprocess(datastrategy):
    def handle_data(self, data:pd.DataFrame)->pd.DataFrame:
        try:
            cols_to_drop = ["customer_zip_code_prefix", "order_item_id","order_approved_at","order_estimated_delivery_date","order_delivered_customer_date", "order_purchase_timestamp","order_delivered_carrier_date"]
            data = data.drop(cols_to_drop, axis=1)
            # Use assignment instead of inplace to avoid chained-assignment warnings
            data["product_weight_g"] = data["product_weight_g"].fillna(data["product_weight_g"].median())
            data["product_length_cm"] = data["product_length_cm"].fillna(data["product_length_cm"].median())
            data["product_height_cm"] = data["product_height_cm"].fillna(data["product_height_cm"].median())
            data["product_width_cm"] = data["product_width_cm"].fillna(data["product_width_cm"].median())
            data["review_comment_message"] = data["review_comment_message"].fillna("No review")

            data = data.select_dtypes(include=[np.number])
            data = data.dropna()

            # Convert integer columns to float64 so MLflow's inferred schema
            # won't treat them as integer columns that cannot represent NaNs.
            int_cols = data.select_dtypes(include=["int8","int16","int32","int64"]).columns
            if len(int_cols) > 0:
                data[int_cols] = data[int_cols].astype("float64")

            return data
        except Exception as e:
            logging.error(f"error processing data{e}")
            raise e

class dataspilit(datastrategy):
    def handle_data(self,data:pd.DataFrame)->Union[pd.DataFrame,pd.Series]:
        try:
            x=data.drop("review_score", axis=1)
            y=data["review_score"]
            xtrain,xtest,ytrain,ytest=train_test_split(x,y,test_size=0.2,random_state=42)
            return xtrain,xtest,ytrain,ytest
        except Exception as e:
            logging.error(f"error spilitng the data{e}")
            raise e

class dataclean:
    def __init__(self,data:pd.DataFrame,strategy:datastrategy):
        self.data=data
        self.strategy=strategy
    def handle_data(self)->Union[pd.DataFrame,pd.Series]:
        try:
            return self.strategy.handle_data(self.data)
        except Exception as e:
            logging.error(f"error handling data {e}")
            raise e

