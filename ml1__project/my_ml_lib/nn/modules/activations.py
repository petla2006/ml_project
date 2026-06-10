# In my_ml_lib/nn/modules/activations.py
from .base import Module

class ReLU(Module):
    """Applies the Rectified Linear Unit function element-wise."""

    def __call__(self, x):
        """
        Forward pass: Applies ReLU activation.

        Args:
            x (Value): Input Value object.

        Returns:
            Value: Output Value object (result of x.relu()).
        """
        print("ReLU: __call__ needs implementation.")
        return x.relu()  

    def __repr__(self):
        return "ReLU()"


class Sigmoid(Module):
    """Applies the Sigmoid function element-wise."""

    def __call__(self, x):
        """
        Forward pass: Applies Sigmoid activation.

        Args:
            x (Value): Input Value object.

        Returns:
            Value: Output Value object (result of x.sigmoid()).
        """

        print("Sigmoid: __call__ needs implementation.")
        return x.sigmoid()  

    def __repr__(self):
        return "Sigmoid()"
