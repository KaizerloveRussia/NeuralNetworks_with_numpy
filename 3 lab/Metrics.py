import numpy as np

def r_squared(y_true, y_pred):
    y_mean = np.mean(y_true)
    return 1 - np.sum(np.square(y_true - y_pred))/np.sum(np.square(y_true - y_mean))