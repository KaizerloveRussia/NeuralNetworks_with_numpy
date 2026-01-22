import numpy as np

class CrossEntropy:
    def get(y_pred, y):
        return -np.sum(y * np.log(y_pred)) / y.shape[0]

    def dget(y_pred, y):
        return y_pred - y
    
class MSE:
    def get(y_pred, y):
        return np.mean(np.square(y_pred - y))

    def dget(y_pred, y):
        n = y.shape[0]
        return (2/n)*(y_pred - y)