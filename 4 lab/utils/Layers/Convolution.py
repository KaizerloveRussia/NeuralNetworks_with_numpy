import numpy as np
from utils.read_data import col2im, im2col

class Conv2D:
    def __init__(self, channel, count_filters, filter_size, stride, padding, activate):
        self.count_filters = count_filters
        self.filter_size = filter_size
        self.stride = stride
        self.padding = padding
        self.activate = activate
        self.channel = channel
        self.weights = np.random.standard_normal((channel, count_filters, filter_size, filter_size)) * 0.01
        self.biases = np.random.standard_normal((1, count_filters)) * 0.01
  
        self.input_col = None
        self.weight_col = None
        
        self.dW = None
        self.db = None

        self.__input_shape = None
        
    def forward(self, input):
        self.__input_shape = input.shape
        batch_size, _, input_height, input_width = input.shape
        output_height = (input_height + 2 * self.padding - self.filter_size) // self.stride + 1
        output_width = (input_width + 2 * self.padding - self.filter_size) // self.stride + 1
        input_col = im2col(input, self.filter_size, self.stride, self.padding)
        weight_col = self.weights.reshape(self.channel, -1).T.reshape(self.count_filters, self.channel * self.filter_size * self.filter_size).T
        self.output = np.dot(input_col, weight_col) + self.biases
        self.output = self.activate.get(self.output.reshape(batch_size, output_height, output_width, -1).transpose(0, 3, 1, 2))
        self.input_col = input_col
        self.weight_col = weight_col
        return self.output

    def backward(self, pred_delta, update=True):
        batch_size, delta_channel, delta_height, delta_width = pred_delta.shape
        delta = self.activate.dget(self.output) * pred_delta
        delta = delta.transpose(0, 2, 3, 1).reshape(batch_size * delta_height * delta_width, delta_channel)
        if update:
            self.db = np.sum(delta, axis=0)
            self.dW = np.dot(self.input_col.T, delta)
            self.dW = self.dW.transpose(1, 0)
            self.dW = self.dW.reshape(self.channel, self.count_filters, self.filter_size, self.filter_size)
        delta_col = np.dot(delta, self.weight_col.T)
        delta = col2im(delta_col, self.__input_shape, self.filter_size, self.stride, self.padding)
        return delta
    
    def get_weights(self):
        return [self.weights]
    
    def get_biases(self):
        return [self.biases]
    
    def update_weights(self, dW, db):
        self.weights -= dW[0]
        self.biases -= db[0]

    def get_dW(self):
        return [self.dW]
    
    def get_db(self):
        return [self.db]