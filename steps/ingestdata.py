import logging
import pandas as pd
from zenml import step
class ingestdata:
    def __init__(self,data_path:str):
        self.datapath=data_path

    def get_Data(self):
        logging.info(f"ingesting data from {self.datapath}")
        return pd.read_csv(self.datapath)

@step
def ingest_data(data_path:str)->pd.DataFrame:
    try:
        ingest_data=ingestdata(data_path)
        df=ingest_data.get_Data()
        return df
    except Exception as e:
        logging.error(f"error while loading data {e}")
        raise e


    
        
    
