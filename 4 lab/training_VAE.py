from sklearn.model_selection import train_test_split
import matplotlib.pyplot as plt
import pickle
from utils.read_data import read_data
from utils.Activation_functions import *
from utils.Optimizers import Adam, GD
from utils.Loss_functions import MSE, KLD, MSE
from Models import VAE

if __name__ == "__main__":
    image_file = 'data/train-images-idx3-ubyte'
    label_file = 'data/train-labels-idx1-ubyte'

    X, y = read_data(image_file, label_file)
    X, y = X[0:4000], y[0:4000]

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=None)

    method = Adam(lr=1e-4)
    model = VAE([KLD, MSE], method)
    epoch_losses = model.train(X_train, y_train, X_test, y_test, epochs=60, batch_size=8)
    print(f"First epoch loss - {epoch_losses[1][0]}\nLast epoch loss - {epoch_losses[1][-1]}")
    with open('model_VAE.pickle', 'wb') as f:
        pickle.dump(model, f)