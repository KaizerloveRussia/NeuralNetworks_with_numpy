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
    
class KLD:
    def get(mu, disp_log):
        return -0.5 * np.sum(1 + disp_log - mu**2 - np.exp(disp_log))
    
    def dget(mu=None, disp_log=None):
        if mu is not None:
            return mu
        elif disp_log is not None:
            return -0.5 + 0.5 * np.exp(disp_log)
        
class CrossEntropy:
    def get(y_pred, y):
        y_pred = np.clip(y_pred, 1e-15, 1 - 1e-15)
        return -np.sum(y * np.log(y_pred)) / y.shape[0]

    def dget(y_pred, y):
        return y_pred - y