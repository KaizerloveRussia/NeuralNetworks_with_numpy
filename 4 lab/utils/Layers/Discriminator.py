import numpy as np
from utils.Layers.LayersContainer import SequentialLayers
from utils.Layers.Convolution import Conv2D
from utils.Layers.Pooling import MaxPool2D
from utils.Layers.Flatten import Flatten
from utils.Layers.Dense import Dense
from utils.Activation_functions import ReLu, Softmax
from utils.read_data import *
rng = np.random.default_rng(42)

class Discriminator:
    def __init__(self, discr_index, loss : list):
        self.loss = loss
        self.discr_index = discr_index
        self.layers = SequentialLayers([
            Conv2D(1, 4, 5, 1, 0, ReLu), 
            MaxPool2D(2),
            Conv2D(4, 12, 5, 1, 0, ReLu),
            MaxPool2D(2),
            Flatten(),
            Dense(192, 120, ReLu),
            Dense(120, 84, ReLu),
            Dense(84, 2, Softmax)
        ])
        self.__gen_index = None
        self.__orig_index = None

    def forward(self, input, orig):
        # На вход подаем выход генератора, шум и оригинальное изображение
        input_all = np.concatenate([input, gen_noise(input.shape), orig], axis=0)
        input_index = np.arange(0, input_all.shape[0])
        y_gen = np.stack(([1, 0],)*input.shape[0]*2, axis=0)
        y_orig = np.stack(([0, 1],)*input.shape[0], axis=0)
        y_inputs = np.concatenate((y_gen, y_orig))
        dataset = list(zip(input_all, y_inputs, input_index))
        rng.shuffle(dataset)
        self.input, self.y, input_index = divide_to_3_arrays(dataset)
        sorted_index = np.argsort(input_index)
        # Сохраняем индексы для сгенерированных картинок и оригиналов
        self.__gen_index = sorted_index[0:input.shape[0]]
        self.__orig_index = sorted_index[input.shape[0]*2:]
        # Сам фидфорвард
        self.output = self.layers.forward(self.input)
        return self.output
    
    def backward(self):
        # Градиент кросс-энтропии
        delta = self.loss[0].dget(self.output, self.y)
        # Бэкпроп в дискриминаторе
        self.layers.backward(delta)
        # Сгенерированные и оригинальные картинки
        gen_out = self.layers.sequence_layer[self.discr_index].output[self.__gen_index]
        orig_out = self.layers.sequence_layer[self.discr_index].output[self.__orig_index]
        # Инициализируем массив под градиенты
        delta = np.zeros_like(self.layers.sequence_layer[self.discr_index].output)
        # Градиент MSE по сгенерированным изображениям
        delta[self.__gen_index] = self.loss[1].dget(gen_out, orig_out)
        # Передаем градиенты в VAE без обновления параметров слоев дискриминатора
        for i in range(self.discr_index, -1, -1):
            if (i != self.discr_index) and (type(self.layers.sequence_layer[i]) != Conv2D) and (type(self.layers.sequence_layer[i]) != MaxPool2D):
                delta = self.layers.sequence_layer[i].backward(delta, self.layers.sequence_layer[i+1].weights, update=False)
            else:
                delta = self.layers.sequence_layer[i].backward(delta, update=False)
        return delta[self.__gen_index]
    
    def get_weights(self):
        return self.layers.get_weights()
    
    def get_biases(self):
        return self.layers.get_biases()
    
    def get_dW(self):
        return self.layers.get_dW()
    
    def get_db(self):
        return self.layers.get_db()
    
    def update_weights(self, dW, db):
        self.layers.update_weights(dW, db)

    def compute_loss(self):
        gen_out = self.output[self.__gen_index]
        orig_out = self.output[self.__orig_index]
        loss = []
        loss.append(self.loss[0].get(self.output, self.y))
        loss.append(self.loss[1].get(orig_out, gen_out))
        return loss