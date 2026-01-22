import numpy as np
from utils.Layers.LayersContainer import *
from utils.Layers.Convolution import Conv2D
from utils.Layers.Pooling import MaxPool2D
from utils.Layers.Flatten import Flatten
from utils.Layers.Dense import Dense
from utils.Layers.Reshaper import Reshaper
from utils.Activation_functions import ReLu, No_activation_fn
rng = np.random.default_rng(42)

class VAE:
    def __init__(self, latense_dim, loss, beta=0.5):
        self.beta = beta
        self.loss = loss
        self.latense_dim = latense_dim
        
        self.encoder = SequentialLayers([
                Conv2D(1, 4, 5, 1, 0, ReLu), 
                MaxPool2D(2),
                Conv2D(4, 12, 5, 1, 0, ReLu),
                MaxPool2D(2),
                Flatten(),
                # Полносвязные слои разнесены параллельно для независимости обработки входа
                ParallelLayers([
                    # На выходе - вектор мат.ожиданий
                    Dense(192, latense_dim, No_activation_fn),
                    # На выходе - вектор логарифмов дисперсий
                    Dense(192, latense_dim, No_activation_fn)
                ])
        ])

        # Полносвязные слои декодера восстанавливают данные из латентного пространства
        self.decoder = SequentialLayers([
            Dense(latense_dim, 50, ReLu),
            Dense(50, 150, ReLu),
            Dense(150, 784, ReLu),
        ])
        self.out = Reshaper()
        self.__weights_shape = []
        self.__biases_shape = []
        self.output = None
        self.__std = None
        self.__eps = None

    def reparametrize(self, mu, disp_log):  
        # Считаем ст. откл. из логарифма дисперсии
        self.__std = np.exp(0.5 * disp_log)
        # Генерим сэмпл из N(0, 1)
        self.__eps = np.random.normal(size=mu.shape)
        # Получаем z
        return mu + self.__std * self.__eps
    
    # Обратная репараметризация для обратного распространения
    def backreparametrize(self, delta):
        delta_mu = delta.copy()
        delta_log_val = delta * 0.5 * self.__std * self.__eps
        return delta_mu, delta_log_val
    
    def forward(self, input):
        self.out.set_output_shape(input.shape)
        self.input = input
        # Прогоняем через кодировщик
        input = self.encoder.forward(input)
        mu, disp_log = input
        # Репараметризуем для обеспечения дифференцируемости 
        input = self.reparametrize(mu, disp_log)
        # Декодируем из латентного представления
        input = self.decoder.forward(input)
        input = self.out.forward(input)
        self.output = input
        return input
    
    def backward(self, pred_delta=None):
        # Ошибка на выходе сети
        delta = self.loss[1].dget(self.out.output, self.input)
        # Добавляем градиент дискриминатора, если используем их в связке
        if pred_delta is not None:
            delta += pred_delta
        # Ришейпим градиент (out = Reshaper)
        delta = self.out.backward(delta)
        # Пропускаем градиенты через декодер
        delta, pred_weights = self.decoder.backward(delta)
        delta = np.matmul(delta, pred_weights)
        # Обратная репараметризация
        mu_delta, log_delta = self.backreparametrize(delta)
        mu, disp_log = self.encoder.output
        # Считаем градиенты мат.ожидания и логарифма дисперсии
        mu_delta += self.beta * self.loss[0].dget(mu=mu)
        log_delta += self.beta * self.loss[0].dget(disp_log=disp_log)
        # Считаем градиенты кодировщика
        delta, pred_weight = self.encoder.backward([mu_delta, log_delta])
        return delta, pred_weight

    def get_weights(self):
        weights = []
        enc_weight = self.encoder.get_weights()
        self.__weights_shape.append(len(enc_weight))
        weights += enc_weight
        dec_weight = self.decoder.get_weights()
        self.__weights_shape.append(len(dec_weight))
        weights += dec_weight
        return weights

    def get_biases(self):
        biases = []
        enc_biases = self.encoder.get_biases()
        self.__biases_shape.append(len(enc_biases))
        biases += enc_biases
        dec_biases = self.decoder.get_biases()
        self.__biases_shape.append(len(dec_biases))
        biases += dec_biases
        return biases
    
    def update_weights(self, dW, db):
        enc_dw = dW[0:self.__weights_shape[0]]
        dec_dw = dW[self.__weights_shape[0]:]
        enc_db = db[0:self.__biases_shape[0]]
        dec_db = db[self.__biases_shape[0]:]
        self.encoder.update_weights(enc_dw, enc_db)
        self.decoder.update_weights(dec_dw, dec_db)

    def get_dW(self):
        dW = []
        encoder_dW = self.encoder.get_dW()
        dW += encoder_dW
        decoder_dW = self.decoder.get_dW()
        dW += decoder_dW
        return dW

    def get_db(self):
        db = []
        db += self.encoder.get_db()
        db += self.decoder.get_db()
        return db
    
    def compute_loss(self):
        loss = []
        encoder_out = self.encoder.output
        encoder_loss = self.loss[0].get(*encoder_out)
        loss.append(encoder_loss)
        decoder_out = self.decoder.output
        decoder_out = self.out.forward(decoder_out)
        decoder_loss = self.loss[1].get(decoder_out, self.input)
        loss.append(decoder_loss)
        return loss