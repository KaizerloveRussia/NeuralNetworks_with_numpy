import numpy as np
from utils import im2col, col2im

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
        # Преобразуем вход в колонки для матричного умножения
        input_col = im2col(input, self.filter_size, self.stride, self.padding)
        # Ришейпим веса для умножения
        weight_col = self.weights.reshape(self.count_filters, -1).T
        # Прямой проход и ришейп в форму входа
        self.output = self.activate.get(np.dot(input_col, weight_col) + self.biases).reshape(batch_size, output_height, output_width, -1).transpose(0, 3, 1, 2)
        self.input_col = input_col
        self.weight_col = weight_col
        return self.output

    def backward(self, pred_delta):
        # Считаем градиент ошибки для текущего слоя
        delta = self.activate.dget(self.output) * pred_delta
        # Ришейпим в двумерный массив, где i-ая строка - градиент для i-го элемента из батча
        delta = delta.transpose(0, 2, 3, 1).reshape(-1, delta.shape[1])
        # Считаем градиенты по смещениям
        self.db = np.sum(delta, axis=0)
        # Считаем градиенты по весам и ришейпим в форму весов свёрточного слоя
        self.dW = np.dot(self.input_col.T, delta).transpose(1, 0).reshape(self.channel, self.count_filters, self.filter_size, self.filter_size)
        # Считаем градиенты для входных данных 
        delta_col = np.dot(delta, self.weight_col.T)
        return col2im(delta_col, self.__input_shape, self.filter_size, self.stride, self.padding)


    def get_weights(self):
        return [self.weights]
    
    def get_biases(self):
        return [self.biases]
    
    def update_weights(self, dW, db):
        self.weights -= dW[0]
        self.biases -= db[0]

    def get_dW(self):
        return self.dW
    
    def get_db(self):
        return self.db