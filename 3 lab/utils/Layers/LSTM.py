import numpy as np
from utils.Activation_functions import Tanh, Sigmoid

class LSTM:
    def __init__(self, input_size, h_size):
        self.input_size = input_size
        self.h_size = h_size
        # Веса забывающего гейта
        self.Wfx = np.random.standard_normal((h_size, input_size)) * 0.01
        self.Wfh = np.random.standard_normal((h_size, h_size)) * 0.01
        # Веса входного гейта
        self.Wix = np.random.standard_normal((h_size, input_size)) * 0.01
        self.Wih = np.random.standard_normal((h_size, h_size)) * 0.01
        # Веса для кандидата на новое состояние контекста и для скрытого состояния ячейки
        self.Wcx = np.random.standard_normal((h_size, input_size)) * 0.01
        self.Wch = np.random.standard_normal((h_size, h_size)) * 0.01
        # Веса выходного гейта
        self.Wox = np.random.standard_normal((h_size, input_size)) * 0.01
        self.Woh = np.random.standard_normal((h_size, h_size)) * 0.01
        # Смещения для забывающего и входного фильтров, кандидата на состояние контекста и выходного фильтра
        self.bf = np.random.standard_normal((h_size)) * 0.01
        self.bi = np.random.standard_normal((h_size)) * 0.01
        self.bc = np.random.standard_normal((h_size)) * 0.01
        self.bo = np.random.standard_normal((h_size)) * 0.01

        self.C = None
        self.h = None

    def forward(self, input, train = True):
        self.input = input
        timesteps = input.shape[0]
        # Массивы для хранения значений гейтов
        self.ft = np.zeros((timesteps, self.h_size))
        self.it = np.zeros((timesteps, self.h_size))
        self.ct = np.zeros((timesteps, self.h_size))
        self.output = np.zeros((timesteps, self.h_size))
        # Если контекста и скр. состояния пока нет, создаем под них пустые массивы
        if self.C is None:
            self.C = np.zeros((timesteps, self.h_size))
        if self.h is None:
            self.h = np.zeros((timesteps, self.h_size))

        # Сохраняем текущее скрытое состояние и контекст (вдруг метод вызван не при обучении)
        current_h = self.h.copy()
        current_C = self.C.copy()

        for t in range(timesteps):
            # Текущий вход ячейки
            xt = self.input[t]
            # Пред. состояние контекста
            prev_C = current_C[t - 1] if t > 0 else np.zeros((self.h_size))
            xt = np.expand_dims(xt, axis=0)
            ht = np.expand_dims(current_h[t - 1], axis=0)
            # Считаем забывающий фильтр
            wfxt = np.matmul(self.Wfx, xt.T).T
            wfht = np.matmul(self.Wfh, ht.T).T
            self.ft[t] = Sigmoid.get(wfxt + wfht + self.bf)
            # Считаем входной фильтр
            wixt = np.matmul(self.Wix, xt.T).T
            wiht  = np.matmul(self.Wih, ht.T).T
            self.it[t] = Sigmoid.get(wixt + wiht + self.bi)
            # Считаем новый контекст
            wcxt = np.matmul(self.Wcx, xt.T).T
            wcht = np.matmul(self.Wch, ht.T).T
            self.ct[t] = Tanh.get(wcxt + wcht + self.bc)
            # Обновляем контекст
            current_C[t] = self.ft[t] * prev_C + self.it[t] * self.ct[t]
            # Считаем выход ячейки
            woxt = np.matmul(self.Wox, xt.T).T
            woht = np.matmul(self.Woh, ht.T).T
            self.output[t] = Sigmoid.get(woxt + woht + self.bo)
            # Обновляем скрытое состояние 
            hs = self.output[t] * Tanh.get(self.C[t])
            current_h[t] = np.expand_dims(hs, axis=0)
        # Если это не просто предикт, то обновляем скр. состояние и контекст в классе
        if train:
            self.h = current_h
            self.C = current_C

        return self.output
    
    def backward(self, delta, pred_weights):
        timesteps = self.input.shape[0]
        # Веса гейтов
        self.dWfx = np.zeros_like(self.Wfx)
        self.dWfh = np.zeros_like(self.Wfh)
        self.dWix = np.zeros_like(self.Wix)
        self.dWih = np.zeros_like(self.Wih)
        self.dWcx = np.zeros_like(self.Wcx)
        self.dWch = np.zeros_like(self.Wch)
        self.dWox = np.zeros_like(self.Wox)
        self.dWoh = np.zeros_like(self.Woh)
        # Смещения гейтов
        self.dbf = np.zeros_like(self.bf)
        self.dbi = np.zeros_like(self.bi)
        self.dbc = np.zeros_like(self.bc)
        self.dbo = np.zeros_like(self.bo)
        # Градиент h в посл. момент времени
        d_h_t = np.matmul(delta, pred_weights)[-1]
        # Новые градиенты для каждого t
        new_delta = np.zeros((timesteps, self.h_size))

        for t in reversed(range(timesteps)):
            # Вход ячейки и пред. скр. состояние
            xt = np.expand_dims(self.input[t], axis=0)
            ht = np.expand_dims(self.h[t - 1], axis=0) if t > 0 else np.zeros((1, self.h_size))
            # Считаем градиенты: скрытого состояния,
            dht = d_h_t * Tanh.dget(self.C[t]) * Sigmoid.dget(self.output[t])
            # контекста
            dct = (d_h_t * self.output[t] * Tanh.dget(self.C[t])) 
            # входного фильтра,
            dit = dct * self.ct[t] * Sigmoid.dget(self.it[t])
            # кандидатного состояния контекста,
            dct_tilde = dct * self.it[t] * Tanh.dget(self.ct[t])
            # забывающего фильтра
            dft = dct * self.C[t] * Sigmoid.dget(self.ft[t])

            # Считаем градиенты весов для забывающего фильтра:
            dft_dw = np.expand_dims(dft, axis=0)
            # относительно x
            self.dWfx += np.dot(dft_dw.T, xt)
            # относительно h
            self.dWfh += np.dot(dft_dw.T, ht)
            # градиент смещений
            self.dbf += dft.flatten()
            # Аналогично считаем градиенты весов для входного фильтра,
            dit_dw = np.expand_dims(dit, axis=0)
            self.dWix += np.dot(dit_dw.T, xt)
            self.dWfh += np.dot(dit_dw.T, ht)
            self.dbi += dit.flatten()
            # нового контекста
            dct_tilde_dw = np.expand_dims(dct_tilde, axis=0)
            self.dWcx += np.dot(dct_tilde_dw.T, xt)
            self.dWch += np.dot(dct_tilde_dw.T, ht)
            self.dbc += dct_tilde.flatten()
            # выходного фильтра
            dht_dw = np.expand_dims(dht, axis=0)
            self.dWox += np.dot(dht_dw.T, xt)
            self.dWoh += np.dot(dht_dw.T, ht)
            self.dbo += dht.flatten()

            # Считаем градиент для следующего таймстепа
            d_h_t = (np.dot(self.Wfh.T, dft) +
                  np.dot(self.Wih.T, dit) +
                  np.dot(self.Wch.T, dct_tilde) +
                  np.dot(self.Woh.T, dht))

            new_delta[t] = d_h_t
        
        return new_delta

    def get_weights(self):
        return [self.Wfx, self.Wfh, self.Wix, self.Wih, self.Wcx, self.Wch, self.Wox, self.Woh]
    
    def get_biases(self):
        return [self.bf, self.bi, self.bc, self.bo]
    
    def update_weights(self, dW, db):
        self.Wfx -= dW[0]
        self.Wfh -= dW[1]
        self.Wix -= dW[2]
        self.Wih -= dW[3]
        self.Wcx -= dW[4]
        self.Wch -= dW[5]
        self.Wox -= dW[6]
        self.Woh -= dW[7]
        self.bf -= db[0]
        self.bi -= db[1]
        self.bc -= db[2]
        self.bo -= db[3]