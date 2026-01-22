import numpy as np

class MaxPool2D:
    def __init__(self, pool_size, stride=None):
        self.pool_size = pool_size
        self.strides = stride if stride is not None else pool_size
        self.__input_shape = None
        self.mask = None

    def forward(self, input):
        self.__input_shape = input.shape
        batch_size, channel, input_height, input_width = self.__input_shape
        output_height = (input_height - self.pool_size) // self.strides + 1
        output_width = (input_width - self.pool_size) // self.strides + 1
        # Разбиваем вход на окна, по которым ходит фильтр
        windows = np.lib.stride_tricks.as_strided(input,
                     shape=(batch_size, channel, output_height, output_width, self.pool_size, self.pool_size),
                     strides=(input.strides[0], input.strides[1],
                              self.strides * input.strides[2],
                              self.strides * input.strides[3],
                              input.strides[2], input.strides[3])
                     )
        # И находим максимум в каждом окне
        output = np.max(windows, axis=(4, 5))
        # Расширяем тензор до размеров входного (для сохранения размерности), дозаполняем максимумами, полученными пулингом
        maxs = output.repeat(2, axis=2).repeat(2, axis=3)
        # Берем часть входного тензора, для которой получили output
        x_window = input[:, :, :output_height * self.strides, :output_width * self.strides]
        # Сравниваем часть входного тензора и дозаполненный тензор: если элементы равны, то max родом отсюда - ставим 1
        self.mask = np.equal(x_window, maxs).astype(int)
        self.output = output
        return output
        
    def backward(self, pred_delta, update=True):
        # Град. с предыдущего слоя
        delta_conv = pred_delta.repeat(self.pool_size, axis=2).repeat(self.pool_size, axis=3)
        # Поэлементное умножение на маску для сохранения градиента для максимумов и обнуления в остальных местах
        delta_masked = np.multiply(delta_conv, self.mask)
        # Тензор градиентов, совпадающий с входным по размерности
        delta = np.zeros(self.__input_shape)
        # Заливаем в него градиент в нужных местах
        delta[:, :, :delta_masked.shape[2], :delta_masked.shape[3]] = delta_masked
        return delta
        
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