from sklearn.model_selection import train_test_split
import numpy as np
import matplotlib.pyplot as plt
rng = np.random.default_rng(42)
import pickle
from Dense import Dense
from Convolution import Conv2D
from Pooling import MaxPool2D
from Flatten import Flatten
from Optimizers import Adam
from Activation_functions import Softmax, ReLu
from Loss_functions import CrossEntropy
from utils import get_batches
from read_data import read_data


class LeNet5:
    def __init__(self, loss, optimizer):
        self.loss = loss
        self.optimizer = optimizer

        self.layers = [
            Conv2D(1, 4, filter_size=5, stride=1, padding=0, activate=ReLu), 
            MaxPool2D(2),
            Conv2D(4, 12, filter_size=5, stride=1, padding=0, activate=ReLu),
            MaxPool2D(2),
            Flatten(),
            Dense(192, 128, ReLu),
            Dense(128, 80, ReLu),
            Dense(80, 10, Softmax)
        ]
        
    def _feedforward(self, X):
        inputs = X
        for i in range(len(self.layers)):
            inputs = self.layers[i].forward(inputs)
        return inputs
    
    def _backprop(self, y):
        # dC/da
        delta = self.loss.dget(self.layers[-1].output, y)
        for i in range(len(self.layers)-1, -1, -1):
            if i != len(self.layers) - 1:
                if (type(self.layers[i]) != Conv2D) and (type(self.layers[i]) != MaxPool2D):
                    # Если это полносвязный слой (и не последний), считаем градиенты с весами пред. слоя
                    delta = self.layers[i].backward(delta, self.layers[i+1].weights)
                else: # В свертку и пулинг отдаем только дельту
                    delta = self.layers[i].backward(delta)
            # Если последний полносвязный слой, то передаем назад ошибку по выходу сети
            else:
                delta = self.layers[i].backward(delta)

    def train(self, X, y, X_test, y_test, epochs=1, batch_size=32):
        weights, biases = [], []
        for i in range(len(self.layers)):
            weights.append(self.layers[i].get_weights())
            biases.append(self.layers[i].get_biases())
        self.optimizer.init_weights(weights, biases)
        epoch_losses = np.array([])
        dataset = list(zip(X, y))
        rng.shuffle(dataset)
        
        plt.ion()
        for i in range(epochs):
            for (X_batch, y_batch) in get_batches(dataset, batch_size):
                X_batch_ex =  np.expand_dims(X_batch, axis=1)
                self._feedforward(X_batch_ex)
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
        y_pred = self.predict(X, loss=True)
        return self.loss.get(y_pred, y)

    def predict(self, X, loss=False):
        X = np.expand_dims(X, axis=1)
        self._feedforward(X)
        pred = self.layers[-1].output
        if loss:
            return pred
        else:
            return np.argmax(pred, axis=1)
    
    def _update_params(self):
        for i in range(len(self.layers)):
            grad_dw = self.layers[i].get_dW()
            grad_db = self.layers[i].get_db()
            dW, db = self.optimizer.calc_step(grad_dw, grad_db, i)
            self.layers[i].update_weights(dW, db)


if __name__ == '__main__':
    image_file = 'datasets/train-images-idx3-ubyte'
    label_file = 'datasets/train-labels-idx1-ubyte'
    X, y = read_data(image_file, label_file)
    X_train, X_test, y_train, y_test = train_test_split(X[0:3500], y[0:3500], test_size=0.3, random_state=42)

    model = LeNet5(CrossEntropy, Adam(lr=1e-4))
    epoch_losses = model.train(X_train, y_train, X_test, y_test, epochs=60)
    print(f"First epoch loss - {epoch_losses[0]}\nLast epoch loss - {epoch_losses[-1]}")
    plt.show()
    with open('models/LeNet.pickle', 'wb') as f:
        pickle.dump(model, f)