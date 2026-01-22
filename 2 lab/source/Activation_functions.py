import numpy as np

class Softmax:
    def get(input):
        e_x = np.exp(input - np.max(input, axis=-1, keepdims=True))
        return e_x / np.sum(e_x, axis=-1, keepdims=True)
    
    def dget(input):
        s = input.reshape(-1, 1)
        return np.diagflat(input) - np.dot(s, s.T)

class ReLu:
    def get(input):
        return np.maximum(0, input)
    
    def dget(input):
        return (input > 0).astype(np.float64)