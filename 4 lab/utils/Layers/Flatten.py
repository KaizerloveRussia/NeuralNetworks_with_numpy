import numpy as np

class Flatten:
    def __init__(self):
        self.__input_shape = None
        self.output = None

    def forward(self, input):
        self.__input_shape = input.shape
        c, f, h, w  = input.shape
        return input.reshape(c, f * h * w)
    
    def backward(self, pred_delta, pred_weights=None, update=True):
        if pred_weights is None:
            return pred_delta.reshape(self.__input_shape)
        return np.matmul(pred_delta, pred_weights).reshape(self.__input_shape)
    
    def get_weights(self):
        return []
    
    def get_biases(self):
        return []
    
    def update_weights(self, dW, db):
        pass

    def get_dW(self):
        return []
    
    def get_db(self):
        return []