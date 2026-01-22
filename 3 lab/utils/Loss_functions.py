import numpy as np

class MSE:
    def get(y_pred, y):
        return np.mean(np.square(y - y_pred))

    def dget(y_pred, y):
        n = y.shape[0]
        return (2/n)*(y_pred - y)
    
class RMSE:
    def get(y_pred, y):
        return np.sqrt(MSE.get(y_pred, y))
    
    def dget(y_pred, y):
       return  -(y - y_pred) / RMSE.get(y_pred, y)