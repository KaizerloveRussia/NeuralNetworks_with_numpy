import numpy as np
import matplotlib.pyplot as plt
from random import randint
rng = np.random.default_rng(17)

def get_gray(image):
    image = image * 255
    image = image.astype(np.uint8)[0]
    image = np.stack((image,)*3, axis=-1)
    return image

# Выбор случайных примеров (по 1) каждого класса
def mnist_sample(X, y, X_orig=None, show=True):
    y = np.argmax(y, axis=1)
    unique_class = np.unique(y)
    if X_orig is not None:
        X_orig = np.expand_dims(X_orig, axis=1)
    images = []
    for unic in unique_class:
        ys = np.where(y == unic)
        rand_index = randint(0, len(ys[0])-1)
        ys = ys[0][rand_index]
        new_image = get_gray(X[0][ys])
        if X_orig is not None:
            orig_image = get_gray(X_orig[ys])
            new_image = np.concatenate((orig_image, new_image), axis=0)
        images.append(new_image)

    sub_row = 2
    sub_col = len(images) // sub_row
    fig, axs = plt.subplots(sub_row, sub_col, figsize=(10, 6))

    for i in range(len(unique_class)):
        axs[i // sub_col][i % sub_col].axis('off')
        axs[i // sub_col][i % sub_col].imshow(images[i])

    if show:
        plt.show()