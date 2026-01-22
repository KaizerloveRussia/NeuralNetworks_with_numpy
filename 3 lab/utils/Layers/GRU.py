import numpy as np
from utils.Activation_functions import Tanh, Sigmoid

class GRU:
    def __init__(self, input_size, h_size):
        self.input_size = input_size
        self.h_size = h_size
        # Веса reset gate
        self.Wrx = np.random.standard_normal((h_size, input_size)) * 0.01
        self.Wrh = np.random.standard_normal((h_size, h_size)) * 0.01
        # Веса update gate
        self.Wzx = np.random.standard_normal((h_size, input_size)) * 0.01
        self.Wzh = np.random.standard_normal((h_size, h_size)) * 0.01
        # Веса для обновленного состояния
        self.Whx = np.random.standard_normal((h_size, input_size)) * 0.01
        self.Whh = np.random.standard_normal((h_size, h_size)) * 0.01
        # Смещения
        self.br = np.random.standard_normal((h_size)) * 0.01
        self.bz = np.random.standard_normal((h_size)) * 0.01
        self.bh = np.random.standard_normal((h_size)) * 0.01
        self.h = None

    def forward(self, input, train = True):
        self.input = input
        timesteps = input.shape[0]
        # Массивы для хранения значений гейтов
        self.rt = np.zeros((timesteps, self.h_size))
        self.zt = np.zeros((timesteps, self.h_size))
        self.h_tilde = np.zeros((timesteps, self.h_size))
        # Если скр. состояния пока нет, создаем пустой массив
        if self.h is None:
            self.h = np.zeros((timesteps, self.h_size))

        # Сохраняем текущее скрытое состояние (вдруг метод вызван не при обучении)
        current_h = self.h.copy()

        for t in range(timesteps):
            # Вход ячейки
            xt = np.expand_dims(self.input[t], axis=0)
            # Пред. скр. состояние ячейки
            ht = current_h[t - 1]  if t > 0 else np.zeros((self.h_size))
            ht = np.expand_dims(ht, axis=0)
            # Считаем сбрасывающий фильтр
            wxr = np.matmul(self.Wrx, xt.T).T
            whr = np.matmul(self.Wrh, ht.T).T
            self.rt[t] = Sigmoid.get(wxr + whr + self.br)
            # Считаем обновляющий фильтр
            wxz = np.matmul(self.Wzx, xt.T).T
            whz = np.matmul(self.Wzh, ht.T).T
            self.zt[t] = Sigmoid.get(wxz + whz + self.bz)
            # Считаем новое состояние на основе входа в момент времени t, предыдущего скр. состояния h
            # и значения reset вентиля
            wxh = np.matmul(self.Whx, xt.T).T
            rth = np.expand_dims(self.rt[t], axis=0)
            rtht = rth * ht
            whh = np.matmul(self.Whh, rtht.T).T
            self.h_tilde[t] = Tanh.get(wxh + whh + self.bh)
            # Обновляем скрытое состояние
            zht = (1 - self.zt[t]) * ht
            zh_t = self.zt[t] * self.h_tilde[t]
            current_h[t] = zht + zh_t
        # Если это не просто предикт, то обновляем скр. состояние в классе
        if train:
            self.h = current_h

        return current_h

    def backward(self, delta, pred_weights):
        timesteps = self.input.shape[0]
        # Веса и смещения гейтов
        self.dWrx = np.zeros_like(self.Wrx)
        self.dWrh = np.zeros_like(self.Wrh)
        self.dWzx = np.zeros_like(self.Wzx)
        self.dWzh = np.zeros_like(self.Wzh)
        self.dWhx = np.zeros_like(self.Whx)
        self.dWhh = np.zeros_like(self.Whh)
        self.dbr = np.zeros_like(self.br)
        self.dbz = np.zeros_like(self.bz)
        self.dbh = np.zeros_like(self.bh)
        # Градиент в последний t
        d_h_t = np.matmul(delta, pred_weights)[-1]
        # Новые градиенты для каждого t
        new_delta = np.zeros((timesteps, self.h_size))

        for t in reversed(range(timesteps)):
            # Вход ячейки и пред. скр. состояние
            xt = np.expand_dims(self.input[t], axis=0)
            ht = np.expand_dims(self.h[t - 1], axis=0) if t > 0 else np.zeros((1, self.h_size))
            # Градиент скрытого состояния
            dh_t = d_h_t * self.zt[t] * Tanh.dget(self.h_tilde[t])
            # Градиент reset и update гейтов
            dr_t = dh_t * ht * Sigmoid.dget(self.rt[t])
            dz_t = d_h_t * Sigmoid.dget(self.zt[t])
            # Считаем градиенты по весам и смещениям для вентилей и скр. состояния
            self.dWrx += np.dot(dr_t.T, xt)
            self.dWrh += np.dot(dr_t.T, ht)
            self.dbr += dr_t.flatten()
            dzt = np.expand_dims(dz_t, axis=0).T
            self.dWzx += np.dot(dzt, xt)
            self.dWzh += np.dot(dzt, ht)
            self.dbz += dz_t.flatten()
            dht = np.expand_dims(dh_t, axis=0).T
            self.dWhx += np.dot(dht, xt)
            self.dWhh += np.dot(dht, ht)
            self.dbh += dh_t.flatten()
            # Считаем градиент для следующего таймстепа
            d_h_t = (np.dot(self.Wzh.T, dz_t) +
                  np.dot(self.Wrh.T, dr_t[0]) +
                  np.dot(self.Whh.T, dh_t))
            new_delta[t] = d_h_t

        return new_delta

    def get_weights(self):
        return [self.Wrx, self.Wrh, self.Wzx, self.Wzh, self.Whx, self.Whh]
    
    def get_biases(self):
        return [self.br, self.bz, self.bh]
    
    def update_weights(self, dW, db):
        self.Wrx -= dW[0]
        self.Wrh -= dW[1]
        self.Wzx -= dW[2]
        self.Wzh -= dW[3]
        self.Whx -= dW[4]
        self.Whh -= dW[5]
        self.br -= db[0]
        self.bz -= db[1]
        self.bh -= db[2]