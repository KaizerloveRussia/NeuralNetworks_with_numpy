import matplotlib.pyplot as plt
import numpy as np
import idx2numpy
from sklearn.manifold import TSNE

def read_data(image_file, label_file):
    X = idx2numpy.convert_from_file(image_file)
    y = idx2numpy.convert_from_file(label_file)

    new_y = np.zeros((y.shape[0], 10))
    for i in range(new_y.shape[0]):
        for j in range(new_y.shape[1]):
            if y[i] == j:
                new_y[i, j] = 1
    y = new_y
    return X, y


if __name__ == '__main__':
    image_file = 'datasets/train-images-idx3-ubyte'
    label_file = 'datasets/train-labels-idx1-ubyte'

    X, y = read_data(image_file, label_file)
    X, y = X[0:3500], y[0:3500]

    X_flat = X.reshape(X.shape[0], -1)
    tsne = TSNE(n_components=2, random_state=42)
    X_tsne = tsne.fit_transform(X_flat)

    plt.figure(figsize=(9, 9))
    scatter = plt.scatter(X_tsne[:, 0], X_tsne[:, 1], c=np.argmax(y, axis=1), cmap='tab10', alpha=0.75)
    plt.colorbar(scatter, ticks=range(10))
    plt.tight_layout()
    plt.show()