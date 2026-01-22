import numpy as np
import idx2numpy
from random import random

def im2col(input_data, filter_size, stride=1, padding=0):
    batch_size, channel, input_height, input_width = input_data.shape
    output_height = (input_height + 2 * padding - filter_size) // stride + 1
    output_width = (input_width + 2 * padding - filter_size) // stride + 1
    img = np.pad(input_data, [(0,0), (0,0), (padding, padding), (padding, padding)], 'constant')
    input_col = np.zeros((batch_size, channel, filter_size, filter_size, output_height, output_width))
    for h in range(filter_size):
        height_max = h + stride * output_height
        for w in range(filter_size):
            width_max = w + stride * output_width
            input_col[:, :, h, w, :, :] = img[:, :, h:height_max:stride, w:width_max:stride]
    input_col = input_col.transpose(0, 4, 5, 1, 2, 3).reshape(batch_size * output_height * output_width, -1)
    return input_col

def col2im(input_col, input_shape, filter_size, stride=1, padding=0):
    batch_size, channel, input_height, input_width = input_shape
    output_height = (input_height + 2 * padding - filter_size) // stride + 1
    output_width = (input_width + 2 * padding - filter_size) // stride + 1
    input_col = input_col.reshape(batch_size, output_height, output_width, channel, filter_size, filter_size).transpose(0, 3, 4, 5, 1, 2)
    img = np.zeros((batch_size, channel, input_height + 2*padding + stride - 1, input_width + 2*padding + stride - 1))
    for h in range(filter_size):
        height_max = h + stride * output_height
        for w in range(filter_size):
            width_max = w + stride * output_width
            img[:, :, h:height_max:stride, w:width_max:stride] += input_col[:, :, h, w, :, :]
    return img[:, :, padding:input_height + padding, padding:input_width + padding]

def get_batches(data, batch_size):
    n = len(data)
    get_X = lambda z: z[0]
    get_y = lambda z: z[1]
    for i in range(0, n, batch_size):
        batch = data[i:i+batch_size]
        yield np.array([get_X(b) for b in batch]), np.array([get_y(b) for b in batch])

def divide_to_2_arrays(data):
    get_X = lambda z: z[0]
    get_y = lambda z: z[1]
    return np.array([get_X(b) for b in data]), np.array([get_y(b) for b in data])

def divide_to_3_arrays(data):
    get_X = lambda z: z[0]
    get_y = lambda z: z[1]
    get_i = lambda z: z[2]
    return np.array([get_X(b) for b in data]), np.array([get_y(b) for b in data]), np.array([get_i(b) for b in data])

def read_data(image_file, label_file):
    X = idx2numpy.convert_from_file(image_file)
    y = idx2numpy.convert_from_file(label_file)
    new_y = np.zeros((y.shape[0], 10))
    for i in range(new_y.shape[0]):
        for j in range(new_y.shape[1]):
            if y[i] == j:
                new_y[i, j] = 1
    y = new_y
    return X / 255.0, y

def gen_noise(shape):
    mu = -1 + random() * 2.
    std = random() * 20.
    return np.random.normal(mu, std, shape)