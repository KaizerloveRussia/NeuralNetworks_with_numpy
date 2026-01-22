from utils.Visualizer import mnist_sample
from utils.read_data import read_data
import pickle

image_file = 'data/train-images-idx3-ubyte'
label_file = 'data/train-labels-idx1-ubyte'
X, y = read_data(image_file, label_file)
X, y = X[4200:6000], y[4200:6000]
model = pickle.load(open('VAE+GAN.pickle', 'rb'))
X_pred = model.predict(X, True)
mnist_sample(X_pred, y, X)