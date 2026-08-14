from sklearn.linear_model import LinearRegression
import logging
from abc import ABC,abstractmethod

class model(ABC):
    @abstractmethod
    def train(self,xtrain,ytrain):
        pass


class linearregressionmodel(model):
    def train(self,xtrain,ytrain,**kwargs):
        try:
            linmodel=LinearRegression(**kwargs)
            linmodel.fit(xtrain,ytrain)
            logging.info("trianing completed")
            return linmodel
        except Exception as e:
            logging.error(f"error training model{e}")
            raise e