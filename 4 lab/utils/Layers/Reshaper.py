class Reshaper:
    def __init__(self):
        self.__output_shape = None
        self.output = None

    def set_output_shape(self, output_shape):
        self.__output_shape = output_shape

    def forward(self, input, mem=True):
        c, f, h, w = self.__output_shape
        output = input.reshape(c, f, h, w)
        if mem:
            self.output = output
        return output
    
    def backward(self, delta, pred_weight=None, update=True):
        c, f, h, w = self.__output_shape
        return delta.reshape(c, f * h * w)
    
    def get_dW(self):
        return []
    
    def get_db(self):
        return []