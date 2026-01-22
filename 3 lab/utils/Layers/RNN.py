import numpy as np

class RMLP:
    def __init__(self, input_size, h_size, activation_fn):
        self.h_size = h_size
        self.W = np.random.standard_normal((h_size, input_size)) * 0.01
        self.U = np.random.standard_normal((h_size, h_size)) * 0.01
        self.b = np.random.standard_normal((h_size)) * 0.01
        self.activation_fn = activation_fn
        self.input = None
        self.h = np.zeros((1, self.h_size))
        self.dW = None
        self.dU = None
        self.db = None

    def forward(self, input):
        self.input = input
        timesteps = input.shape[0]
        # Выходы в моменты времени t
        output = np.zeros((timesteps, self.h_size))

        for t in range(timesteps):
            xt = np.expand_dims(self.input[t], axis=0)
            Wxt = np.matmul(self.W, xt.T).T
            Uht = np.matmul(self.U, self.h.T).T
            # Считаем и обновляем скрытое состояние в момент времени t
            self.h = self.activation_fn.get(Wxt + Uht + self.b)
            output[t] = self.h
        return output
    
    def backward(self, delta, pred_weights):
        timesteps = self.input.shape[0]
        self.dW = np.zeros_like(self.W)
        self.dU = np.zeros_like(self.U)
        self.db = np.zeros_like(self.b)
        # Градиент скр. состояния в посл. момент t
        d_h_t = np.matmul(delta, pred_weights)[-1]
        new_delta = np.zeros((timesteps, self.h_size))

        # Идем по временным шагам от конца к началу
        for t in reversed(range(timesteps)):
            xt = np.expand_dims(self.input[t], axis=0)
            # Считаем производную ф. активации от текущего скрытого состояния и умножаем на градиент скрытого состояния
            dtanh = self.activation_fn.dget(self.h) * d_h_t
            # Считаем градиент для весов W
            self.dW += np.outer(dtanh, xt.T)
            # Считаем градиент для весов U (если первый временной шаг, то в качестве h используем вектор нулей)
            self.dU += np.outer(dtanh, self.h if t > 0 else np.zeros(self.h_size))
            # Градиент по смещениям
            self.db += dtanh.flatten()
            # Считаем градиент скрытого состояния для следующего t
            d_h_t = np.dot(self.U, dtanh.T).T
            new_delta[t] = d_h_t
        return new_delta
    
    def update_weights(self, dW, db):
        self.W -= dW[0]
        self.U -= dW[1]
        self.b -= db[0]

    def get_weights(self):
        return [self.W, self.U]
    
    def get_biases(self):
        return [self.b]