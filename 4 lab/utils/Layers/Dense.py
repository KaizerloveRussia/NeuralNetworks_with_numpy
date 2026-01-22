import numpy as np

class Dense:
    def __init__(self, input_size, count, activation_fn, value_b=None):
        self.count = count
        self.weights = np.random.standard_normal((count, input_size))  * 0.01
        if value_b is None:
            self.biases = np.random.standard_normal((1, count)) * 0.01
        else:
            self.biases = np.ones((1, count)) * value_b
        self.activation_fn = activation_fn

        self.input = None
        self.output = None

        self.dW = None
        self.db = None

    def forward(self, input, *args):
        self.input = input
        self.output = np.matmul(input, self.weights.T) + self.biases
        self.output = self.activation_fn.get(self.output)
        return self.output
    
    def backward(self, pred_delta, pred_weights=None, update=True):
        new_delta = None
        if pred_weights is None:
            new_delta = pred_delta
        else:
            new_delta = self.activation_fn.dget(self.output) * np.matmul(pred_delta, pred_weights)

        if update:
            self.dW = np.matmul(new_delta.T, self.input)
            if len(new_delta.shape) == 1:
                self.db = new_delta
            else:
                self.db = np.sum(new_delta, axis=0)
        return new_delta

    def update_weights(self, dW, db):
        self.weights -= dW[0]
        self.biases -= db[0]

    def get_weights(self):
        return [self.weights]
    
    def get_biases(self):
        return [self.biases]
    
    def get_dW(self):
        return [self.dW]
    
    def get_db(self):
        return [self.db]