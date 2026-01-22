import numpy as np

class Dense:
    def __init__(self, input_size, count, activate):
        self.count = count
        self.weights = np.random.standard_normal((count, input_size))  * 0.01
        self.biases = np.random.standard_normal((1, count)) * 0.01
        self.activate = activate

        self.input = None
        self.output = None

        self.dW = None
        self.db = None

    def forward(self, input):
        self.input = input
        self.output = np.matmul(input, self.weights.T) + self.biases
        self.output = self.activate.get(self.output)
        return self.output
    
    def backward(self, pred_delta, pred_weights):
        return self.activate.dget(self.output) * np.matmul(pred_delta, pred_weights)

    def calc_dW(self, delta):
        self.dW = np.matmul(delta.T, self.input)

    def calc_db(self, delta):
        if len(delta.shape) == 1:
            self.db = delta
        else:
            self.db = np.sum(delta, axis=0)

    def update_weights(self, dW, db):
        self.weights -= dW[0]
        self.biases -= db[0]

    def get_weights(self):
        return [self.weights]
    
    def get_biases(self):
        return [self.biases]