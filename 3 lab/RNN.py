import numpy as np
from utils.Layers.Dense import Dense
from utils.Layers.RNN import RMLP
from utils.Activation_functions import *
from utils.Optimizers import *
import matplotlib.pyplot as plt
from utils.read_data import get_batches
from sklearn.model_selection import train_test_split
import matplotlib.pyplot as plt
import pickle
from utils.read_data import read_data
from utils.Activation_functions import *
from utils.Optimizers import Adam
from utils.Loss_functions import MSE


class RNN:
    def __init__(self, loss, optimizer):
        self.loss = loss
        self.optimizer = optimizer

        self.layers = [
            RMLP(8, 40, Tanh),
            Dense(40, 1, No_activation_fn)
        ]

    def _feedforward(self, X):
        inputs = X
        for i in range(len(self.layers)):
            inputs = self.layers[i].forward(inputs)
        return inputs
    
    def _backprop(self, y):
        # Вытягиваем выход последнего слоя 
        output_flatten = self.layers[-1].output.flatten()
        # Ошибка на последнем слое
        delta = np.expand_dims(self.loss.dget(output_flatten, y), axis=1)
        # Бэкпроп
        for i in range(len(self.layers)-1, -1, -1):
            if i != len(self.layers) - 1:
                delta = self.layers[i].backward(delta, self.layers[i+1].weights)
            # Градиент по весам и смещениям
            if type(self.layers[i]) == Dense:
                self.layers[i].calc_dW(delta)
                self.layers[i].calc_db(delta)

    def _update_params(self):
        for i in range(len(self.layers)):
            weights_grad = []
            # Идем по слоям, записываем градиенты весов и скрытого состояния в случае RMLP
            if type(self.layers[i]) == RMLP:
                weights_grad.append(self.layers[i].dW)
                weights_grad.append(self.layers[i].dU)
            else:
                # и просто весов в случае полносвязного слоя
                weights_grad.append(self.layers[i].dW)
            # Обновляем веса и смещения
            dW, db = self.optimizer.calc_step(weights_grad, self.layers[i].db, i)
            self.layers[i].update_weights(dW, db)

    def train(self, X, y, X_test, y_test, epochs=1, batch_size=4):
        weights, biases = [], []
        for i in range(len(self.layers)):
            weights.append(self.layers[i].get_weights())
            biases.append(self.layers[i].get_biases())
        self.optimizer.init_weights(weights, biases)
        epoch_losses = np.array([])
        dataset = list(zip(X, y))

        plt.ion()
        for i in range(epochs):
            for (X_batch, y_batch) in get_batches(dataset, batch_size):
                self._feedforward(X_batch)
                self._backprop(y_batch)
                self._update_params()

            epoch_losses = np.append(epoch_losses, self._compute_loss(X_test, y_test))
            plt.plot(epoch_losses, c='green')
            plt.xlabel('Эпохи')
            plt.ylabel('Loss')
            plt.draw()
            plt.gcf().canvas.flush_events()
        plt.ioff()
        return epoch_losses
        
    def _compute_loss(self, X, y):
        y_pred = self.predict(X).flatten()
        loss = self.loss.get(y_pred, y)
        return loss
    
    def predict(self, X):
        self._feedforward(X)
        return self.layers[-1].output


if __name__ == "__main__":
    X, y = read_data('datasets/Steel_industry_data.csv')
    X, y = X[0:25000], y[0:25000]
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=42)
    model = RNN(MSE, Adam(lr=1e-5))
    epoch_losses = model.train(X_train, y_train, X_test, y_test, epochs=17, batch_size=8)
    print(f"First epoch loss - {epoch_losses[0]}\nLast epoch loss - {epoch_losses[-1]}")
    plt.show()
    with open('model_rnn.pickle', 'wb') as f:
        pickle.dump(model, f)