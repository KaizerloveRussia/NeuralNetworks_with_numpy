from sklearn.model_selection import train_test_split
import pickle
from utils.read_data import *
from utils.Activation_functions import *
from utils.Optimizers import Adam
from utils.Loss_functions import MSE, KLD, CrossEntropy
from Model import VAEGAN
rng = np.random.default_rng(17)

if __name__ == "__main__":
    image_file = 'data/train-images-idx3-ubyte'
    label_file = 'data/train-labels-idx1-ubyte'
    X, y = read_data(image_file, label_file)
    dataset = list(zip(X, y))
    rng.shuffle(dataset)
    X, y = divide_to_2_arrays(dataset)
    X, y = X[0:4200], y[0:4200]

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=42)

    model = VAEGAN(10, 0.01, 2, 5, [[KLD, MSE], [CrossEntropy, MSE]], [Adam(lr=1e-4), Adam(lr=1e-6)])
    epoch_losses = model.train(X_train, y_train, X_test, y_test, epochs=100, batch_size=8)
    print(f"First epoch loss - {epoch_losses[1][0]}\nLast epoch loss - {epoch_losses[1][-1]}")
    with open('model_VAE+GAN.pickle', 'wb') as f:
        pickle.dump(model, f)