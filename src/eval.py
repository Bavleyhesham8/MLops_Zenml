import logging
from abc import ABC,abstractmethod
import numpy as np
from sklearn.metrics import mean_squared_error, r2_score
class eval(ABC):
    @abstractmethod
    def eval_score(self,ytrue:np.ndarray,ypre:np.ndarray):
        pass


class mse(eval):
    def eval_score(self, ytrue:np.ndarray,ypre:np.ndarray):
        try:
            logging.info("calc mse")
            mse=mean_squared_error(ytrue,ypre)
            logging.info(f"mse : {mse}")
            return mse
        except Exception as e:
            logging.error(f"error in calc mse{e}")
            raise e

class r2(eval):
    def eval_score(self, ytrue:np.ndarray,ypre:np.ndarray):
        try:
            logging.info("calc r2")
            r2_val = r2_score(ytrue,ypre)
            logging.info(f"r2 : {r2_val}")
            return r2_val
        except Exception as e:
            logging.error(f"error in calc r2{e}")
            raise e

class rmse(eval):
    def eval_score(self, ytrue:np.ndarray,ypre:np.ndarray):
        try:
            logging.info("calc rmse")
            mse_val = mean_squared_error(ytrue, ypre)
            rmse_val = np.sqrt(mse_val)
            logging.info(f"rmse : {rmse_val}")
            return rmse_val
        except Exception as e:
            logging.error(f"error in calc rmse{e}")
            raise e