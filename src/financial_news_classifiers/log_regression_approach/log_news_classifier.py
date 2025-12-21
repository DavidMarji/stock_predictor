import sys
import os

current_dir = os.path.dirname(os.path.abspath(__file__))
sys.path.append(os.path.join(current_dir, '../../'))

from classifier import Classifier

class LogNewsClassifier(Classifier):

    # where the learning rate is the gradient step size, 
    # the reg_lambda is used for L2 regularization
    # max_iter is the max number of passes over the dataset
    # batch_size is the number of samples per gradient update
    # and random state is the seed used for random to ensure reproducibility if needed
    # and extra is a model specific extra input that can be defined to what the user wants
    def __init__(self, num_features, num_classes, 
                learning_rate = 0.01, reg_lambda = 0.001, max_iter = 750, batch_size = 128, random_state = 0):
        
        self.num_features = num_features
        self.num_classes = num_classes
        self.hyperparams = {

            learning_rate : learning_rate,
            reg_lambda : reg_lambda,
            max_iter : max_iter,
            batch_size : batch_size,
            random_state : random_state

        }

    def fit(self, X, y):
        return

    def predict_proba(self, X):
        return
    
    def predict(self, X):
        return