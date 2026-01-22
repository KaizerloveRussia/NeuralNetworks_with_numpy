import numpy as np
from utils.Layers.Convolution import Conv2D
from utils.Layers.Pooling import MaxPool2D

class SequentialLayers:
    def __init__(self, sequence_layer):
        self.sequence_layer = sequence_layer
        self.__weights_shape = []
        self.__biases_shape = []
        self.output = None

    def forward(self, input):
        for i in range(len(self.sequence_layer)):
            input = self.sequence_layer[i].forward(input)
        self.output = input
        return self.output

    def backward(self, delta, pred_weights=None, update=True):
        for i in range(len(self.sequence_layer)-1, -1, -1):
            if (i != len(self.sequence_layer)-1) and (type(self.sequence_layer[i]) != Conv2D) and (type(self.sequence_layer[i]) != MaxPool2D):
                if type(self.sequence_layer[i + 1]) == ParallelLayers:
                    delta = self.sequence_layer[i].backward(delta, update=update)
                else:
                    delta = self.sequence_layer[i].backward(delta, self.sequence_layer[i+1].weights, update=update)
            else:
                delta = self.sequence_layer[i].backward(delta, update=update)

        return delta, self.sequence_layer[0].weights
    
    def get_weights(self):
        weights = []
        for i in range(len(self.sequence_layer)):
            p_weight = self.sequence_layer[i].get_weights()
            self.__weights_shape.append(len(p_weight))
            weights += p_weight
        return weights
    
    def get_biases(self):
        biases = []
        for i in range(len(self.sequence_layer)):
            p_biases = self.sequence_layer[i].get_biases()
            self.__biases_shape.append(len(p_biases))
            biases += p_biases
        return biases
    
    def update_weights(self, dW, db):
        pointer_weight = 0
        pointer_biases = 0
        for i in range(len(self.sequence_layer)):
            current_shape_weight = self.__weights_shape[i]
            d_weight = dW[pointer_weight:pointer_weight+current_shape_weight]
            pointer_weight += current_shape_weight
            current_shape_biases = self.__biases_shape[i]
            d_biases = db[pointer_biases:pointer_biases+current_shape_biases]
            pointer_biases += current_shape_biases
            self.sequence_layer[i].update_weights(d_weight, d_biases)
            
    def get_dW(self):
        dW = []
        for i in range(len(self.sequence_layer)):
            dW += self.sequence_layer[i].get_dW()
        return dW

    def get_db(self):
        db = []
        for i in range(len(self.sequence_layer)):
            db += self.sequence_layer[i].get_db()
        return db
    
    
class ParallelLayers:
    def __init__(self, parallel_layer):
        self.parallel_layer = parallel_layer
        self.__weights_shape = []
        self.__biases_shape = []

    def forward(self, input):
        output = []
        for i in range(len(self.parallel_layer)):
            output.append(self.parallel_layer[i].forward(input))
        return output
    
    def backward(self, pred_delta, pred_weights=None, update=True):
        new_delta = []
        for i in range(len(self.parallel_layer)):
            if (pred_weights is not None) and (type(self.sequence_layer[i]) != Conv2D) and (type(self.sequence_layer[i]) != MaxPool2D):
                self.parallel_layer[i].backward(pred_delta[i], pred_weights[i], update=update)
            else:
                delta = self.parallel_layer[i].backward(pred_delta[i], update=update)
                new_delta.append(np.matmul(delta, self.parallel_layer[i].weights))

        new_delta = np.sum(new_delta, axis=0)
        return new_delta

    def get_weights(self):
        weights = []
        for i in range(len(self.parallel_layer)):
            p_weight = self.parallel_layer[i].get_weights()
            self.__weights_shape.append(len(p_weight))
            weights += p_weight
        return weights
    
    def get_biases(self):
        biases = []
        for i in range(len(self.parallel_layer)):
            p_biases = self.parallel_layer[i].get_biases()
            self.__biases_shape.append(len(p_biases))
            biases += p_biases
        return biases
    
    def update_weights(self, dW, db):
        pointer_weight = 0
        pointer_biases = 0
        for i in range(len(self.parallel_layer)):
            current_shape_weight = self.__weights_shape[i]
            d_weight = dW[pointer_weight:pointer_weight+current_shape_weight]
            pointer_weight += current_shape_weight
            current_shape_biases = self.__biases_shape[i]
            d_biases = db[pointer_biases:pointer_biases+current_shape_biases]
            pointer_biases += current_shape_biases
            self.parallel_layer[i].update_weights(d_weight, d_biases)

    def get_dW(self):
        dW = []
        for i in range(len(self.parallel_layer)):
            dW += self.parallel_layer[i].get_dW()
        return dW

    def get_db(self):
        db = []
        for i in range(len(self.parallel_layer)):
            db += self.parallel_layer[i].get_db()
        return db