# my_ml_lib/nn/modules/linear.py
import numpy as np
from .base import Module
from my_ml_lib.nn.autograd import Value

class Linear(Module):

    def __init__(self, in_features, out_features, bias=True):
        """
        Initializes the Linear layer.

        Args:
            in_features (int): Size of each input sample (number of input features).
            out_features (int): Size of each output sample (number of output features).
            bias (bool): If set to False, the layer will not learn an additive bias.
                         Default: True
        """

        super().__init__() 
        self.in_features = in_features
        self.out_features = out_features

        scale = np.sqrt(2.0 / in_features)
        self.weight = Value(scale * np.random.randn(in_features, out_features), label='weight')

        if bias:
   
            self.bias = Value(np.zeros(out_features), label='bias')
        else:

            self.register_parameter('bias', None)

    def __call__(self, x: Value) -> Value:                   
        
        # --- TODO: Implement the forward pass ---
        # Calculate the linear transformation: 
        # Remember to use the Value operations (__matmul__, __add__) to ensure
        # the computation graph is built correctly.

        # --- TODO: Step 1: Matrix Multiplication ---
        # Multiply the input 'x' by the layer's weight 'self.weight'.
        # Hint: Use the '@' operator (which calls Value.__matmul__).
        
        out = x @ self.weight 

        # --- TODO: Step 2: Add Bias (Optional) ---
        # Check if a bias term exists (i.e., if self.bias is not None).
        # If it exists, add it to the result of the matrix multiplication.
        # Hint: Use the '+' operator (which calls Value.__add__).
       
        if self.bias is not None:
            out = out + self.bias 

        return out 

    def __repr__(self):
        has_bias = self._parameters.get('bias', None) is not None
        return f"Linear(in_features={self.in_features}, out_features={self.out_features}, bias={has_bias})"
