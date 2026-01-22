import numpy as np
import matplotlib.pyplot as plt
from utils.Layers.VAE import VAE
from utils.Layers.Discriminator import Discriminator
from utils.read_data import get_batches
from utils.Visualizer import mnist_sample
rng = np.random.default_rng(42)

class VAE:
    def __init__(self, loss_fn : list, optimizer):
        self.loss_fn = loss_fn
        self.optimizer = optimizer

        self.layers = [
            VAE(10, loss_fn, 0.001)
        ]

    def _feedforward(self, X):
        inputs = X
        for i in range(len(self.layers)):
            inputs = self.layers[i].forward(inputs)
        return inputs
    
    def _backprop(self, y):
        delta = self.layers[0].backward()

    def _update_params(self):
        for i in range(len(self.layers)):
            grad_dw = self.layers[i].get_dW()
            grad_db = self.layers[i].get_db()
            dW, db = self.optimizer.calc_step(grad_dw, grad_db, i)
            self.layers[i].update_weights(dW, db)

    def train(self, X, y, X_test, y_test, epochs=1, batch_size=4):
        weights = []
        biases = []
        for i in range(len(self.layers)):
            weights.append(self.layers[i].get_weights())
            biases.append(self.layers[i].get_biases())

        self.optimizer.init_weights(weights, biases)

        epoch_losses = [[], []]
        dataset = list(zip(X, y))
        rng.shuffle(dataset)
        
        for i in range(epochs):
            for (X_batch, y_batch) in get_batches(dataset, batch_size):
                X_batch_ex =  np.expand_dims(X_batch, axis=1)
                self._feedforward(X_batch_ex)
                self._backprop(X_batch_ex)
                self._update_params()
            loss = self._compute_loss(X_test, y_test)
            epoch_losses[0].append(loss[0])
            epoch_losses[1].append(loss[1])
            plt.figure(300)
            fig, axs = plt.subplots(1, 2, figsize=(12, 7))
            axs[0].plot(epoch_losses[0], c='green')
            axs[0].set_title("KLD")
            axs[1].plot(epoch_losses[1], c='green')
            axs[1].set_title("MSE")
            plt.savefig('VAE_loss.png')
        return epoch_losses

    def _compute_loss(self, X, y):
        pred = self.predict(X, loss=True)
        plt.figure(200)
        mnist_sample(pred, y, X, False)
        loss = []
        for i in range(len(self.layers)):
            loss += self.layers[i].compute_loss()
        return loss

    def predict(self, X, loss=False):
        X = np.expand_dims(X, axis=1)
        self._feedforward(X)
        pred = self.layers[-1].output
        if loss:
            return pred
        else:
            return np.argmax(pred, axis=1)
        
class VAEGAN:
    def __init__(self, latense_dim, beta, gan_index, vae_only_epochs_count, loss_fn : list[list], optimizer):
        # Сначала обучаем только VAE
        self.vae_only_epochs_count = vae_only_epochs_count
        self.loss_fn = loss_fn
        self.optimizer = optimizer

        self.layers = [
            VAE(latense_dim, loss_fn[0], beta),
            Discriminator(gan_index, loss_fn[1])
        ]
        self.__i = 0

    def _feedforward(self, X):
        inputs = X
        inputs = self.layers[0].forward(inputs)
        if self.__i >= self.vae_only_epochs_count:
            inputs = self.layers[1].forward(inputs, X)
        return inputs
    
    def _backprop(self):
        delta = None
        if self.__i >= self.vae_only_epochs_count:
            delta = self.layers[1].backward()
        delta = self.layers[0].backward(delta)

    def __update_params_by_index(self, i):
        grad_dw = self.layers[i].get_dW()
        grad_db = self.layers[i].get_db()
        dW, db = self.optimizer[i].calc_step(grad_dw, grad_db, i)
        self.layers[i].update_weights(dW, db)

    def _update_params(self):
        self.__update_params_by_index(0)
        if self.__i  >= self.vae_only_epochs_count:
            self.__update_params_by_index(1)
        
    def train(self, X, y, X_test, y_test, epochs=1, batch_size=4):
        weights = []
        biases = []
        for i in range(len(self.layers)):
            weights.append(self.layers[i].get_weights())
            biases.append(self.layers[i].get_biases())
            self.optimizer[i].init_weights(weights, biases)

        epoch_losses = [[],[], [], []]
        dataset = list(zip(X, y))
        rng.shuffle(dataset)
        
        for i in range(epochs):
            self.__i = i
            for (X_batch, y_batch) in get_batches(dataset, batch_size):
                X_batch_ex =  np.expand_dims(X_batch, axis=1)
                self._feedforward(X_batch_ex)
                self._backprop()
                self._update_params()
            loss = self._compute_loss(X_test, y_test)
            epoch_losses[0].append(loss[0])
            epoch_losses[1].append(loss[1])
            plt.figure(300)
            fig, axs = plt.subplots(2, 2, figsize=(12, 7))
            axs[0, 0].plot(epoch_losses[0], c='green')
            axs[0, 0].set_title("KLD (энкодер)")
            axs[0, 1].plot(epoch_losses[1], c='green')
            axs[0, 1].set_title("MSE (декодер)")
            if self.__i >= self.vae_only_epochs_count:
                epoch_losses[2].append(loss[2])
                epoch_losses[3].append(loss[3])
                axs[1, 0].plot(epoch_losses[2], c='green')
                axs[1, 0].set_title("Кросс-энтропия (дискриминатор)")
                axs[1, 1].plot(epoch_losses[3], c='green')
                axs[1, 1].set_title("MSE (дискриминатор)")
            plt.savefig('VAE+GAN_loss.png')
            plt.close()
        return epoch_losses

    def _compute_loss(self, X, y):
        pred = self.predict(X, loss=True)
        plt.figure(200)
        mnist_sample(pred[0], y, X, False)
        loss = []
        loss += self.layers[0].compute_loss()
        if self.__i >= self.vae_only_epochs_count:
            loss += self.layers[1].compute_loss()
        return loss

    def predict(self, X, loss=False):
        X = np.expand_dims(X, axis=1)
        self._feedforward(X)
        pred = []
        pred.append(self.layers[0].output)
        if self.__i >= self.vae_only_epochs_count:
            pred.append(self.layers[1].output)
        if loss:
            return pred
        else:
            return np.argmax(pred, axis=1)