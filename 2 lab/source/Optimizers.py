import numpy as np

class GD:
    def __init__(self, lr=1e-3):
        self.lr = lr

    def calc_step(self, dW, db):
        final_dW = []
        final_db = []
        for we in dW:
            final_dW.append(self.lr * we)

        for be in db:
            final_db.append(self.lr * be)
        return final_dW, final_db

class Adam:
    def __init__(self, lr=1e-3, beta_1=0.9, beta_2=0.999, eps=1e-7):
        self.lr = lr
        self.beta_1=beta_1
        self.beta_2=beta_2
        self.eps=eps

        self.t = 1
        self.mW = None
        self.mb = None
        self.vW = None
        self.vb = None

    def init_weights(self, weights, biases):
        self.mW = [np.zeros_like(w) for w in weights]
        self.mb = [np.zeros_like(b) for b in biases]
        self.vW = [np.zeros_like(w) for w in weights]
        self.vb = [np.zeros_like(w) for w in biases]

    def calc_step(self, dW, db, *args):
        i = args[0]
        if len(dW) > 0:
            self.mW[i] = self.beta_1*self.mW[i] + (1-self.beta_1)*dW
            self.mb[i] = self.beta_1*self.mb[i] + (1-self.beta_1)*db

            self.vW[i] = self.beta_2*self.vW[i] + (1-self.beta_2)*(dW**2)
            self.vb[i] = self.beta_2*self.vb[i] + (1-self.beta_2)*(db**2)

            mW_corr = self.mW[i] / (1-self.beta_1**self.t)
            mb_corr = self.mb[i] / (1-self.beta_1**self.t)
            vW_corr = self.vW[i] / (1-self.beta_2**self.t)
            vb_corr = self.vb[i] / (1-self.beta_2**self.t)
            
            if i % (len(self.mW) - 1) == 0:
                self.t += 1
            return self.lr*mW_corr / (np.sqrt(vW_corr)+self.eps), self.lr*mb_corr / (np.sqrt(vb_corr)+self.eps)
        else:
            return None, None