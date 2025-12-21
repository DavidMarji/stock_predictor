# just an abstract superclass of the future classifiers used in this project
from abc import ABC, abstractmethod

# classifier is an abstract class
class Classifier(ABC):

    @abstractmethod
    def fit(self, X, y):
        return
    
    # returns predicted probability
    @abstractmethod
    def predict_proba(self, X):
        return
    
    @abstractmethod
    def predict(self, X):
        return