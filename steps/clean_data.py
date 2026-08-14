import logging
import pandas as pd
from zenml import step
from src.data_clean import dataclean, dataprocess, dataspilit
from typing_extensions import Annotated
from typing import Tuple
@step
def clean_data(df:pd.DataFrame)->Tuple[
    Annotated[pd.DataFrame,"xtrain"],
    Annotated[pd.DataFrame,"xtest"],
    Annotated[pd.Series,"ytrain"],
    Annotated[pd.Series,"ytest"],

]:
    try:
        processstrategy = dataprocess()
        data_cleaner = dataclean(df, processstrategy)
        processed = data_cleaner.handle_data()
        split_strategy = dataspilit()
        xtrain, xtest, ytrain, ytest = split_strategy.handle_data(processed)
        logging.info("data cleaning completed")
        return xtrain, xtest, ytrain, ytest
    except Exception as e:
        logging.error(f"faield clean data {e}")
        raise e
