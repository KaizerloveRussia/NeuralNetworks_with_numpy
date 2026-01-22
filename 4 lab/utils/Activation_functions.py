import numpy as np

class Tanh:
    def get(input):
        return np.tanh(input)
    
    def dget(input):
        return 1 - input**2
    
class Sigmoid:
    def get(input):
        return 1 / (1 + np.exp(-input))
    
    def dget(input):
        return input * (1 - input)

class ReLu:
    def get(input):
        return np.maximum(0, input)
    
    def dget(input):
        return (input > 0).astype(np.float64)

class Softmax:
    def get(input):
        e_x = np.exp(input - np.max(input, axis=-1, keepdims=True))
        return e_x / np.sum(e_x, axis=-1, keepdims=True)
    
    def dget(input):
        s = input.reshape(-1, 1)
        return np.diagflat(input) - np.dot(s, s.T)

class No_activation_fn:
    def get(input):
        return input
    
    def dget(input):
        return 1.0