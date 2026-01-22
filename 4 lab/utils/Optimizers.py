import numpy as np

class GD:
    def __init__(self, lr=1e-2):
        self.lr = lr

    def init_weight(self, weights, biases):
        pass

    def calc_step(self, dW, db, *args):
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
        self.mW = []
        self.mb = []
        self.vW = []
        self.vb = []

    def init_weights(self, weights, biases):
        for we in weights:
            self.mW.append([np.zeros_like(w) for w in we])
            self.vW.append([np.zeros_like(w) for w in we])
        
        for be in biases:
            self.mb.append([np.zeros_like(b) for b in be])
            self.vb.append([np.zeros_like(w) for w in be])

    def calc_step(self, dW, db, *args):
        i = args[0]
        final_dW = []
        final_db = []
        
        for cw in range(len(self.mW[i])):
            self.mW[i][cw] = self.beta_1*self.mW[i][cw] + (1-self.beta_1)*dW[cw]
            self.vW[i][cw] = self.beta_2*self.vW[i][cw] + (1-self.beta_2)*(dW[cw]**2)
            mW_corr = self.mW[i][cw] / (1-self.beta_1**self.t)
            vW_corr = self.vW[i][cw] / (1-self.beta_2**self.t)
            final_dW.append(self.lr*mW_corr / (np.sqrt(vW_corr)+self.eps))

        for cb in range(len(self.mb[i])):
            self.mb[i][cb] = self.beta_1*self.mb[i][cb] + (1-self.beta_1)*db[cb]
            self.vb[i][cb] = self.beta_2*self.vb[i][cb] + (1-self.beta_2)*(db[cb]**2)

            mb_corr = self.mb[i][cb] / (1-self.beta_1**self.t)
            vb_corr = self.vb[i][cb] / (1-self.beta_2**self.t)
            final_db.append(self.lr*mb_corr / (np.sqrt(vb_corr)+self.eps))
        
        if len(self.mW) == 1:
            self.t += 1
        elif i % (len(self.mW) - 1) == 0:
            self.t += 1
        return final_dW, final_db