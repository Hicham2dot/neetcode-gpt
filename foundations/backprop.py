import numpy as np
from numpy.typing import NDArray
from typing import Tuple


class Solution:
    def backward(self, x: NDArray[np.float64], w: NDArray[np.float64], b: float, y_true: float) -> Tuple[NDArray[np.float64], float]:
        # x: 1D input array
        # w: 1D weight array
        # b: scalar bias
        # y_true: true target value
        #
        # Forward: z = dot(x, w) + b, y_hat = sigmoid(z)
        # Loss: L = 0.5 * (y_hat - y_true)^2
        # Return: (dL_dw rounded to 5 decimals, dL_db rounded to 5 decimals)
        n=len(x)
        result1=np.zeros(n)
        result2=0
        z=0
        for i in range (n):
            z+=w[i]*x[i]
        z+=b
        activ=1/(1+np.exp(-z))

        for i in range (n):
            result1[i]=(activ-y_true)*activ*(1-activ)*x[i]

        result2=(activ-y_true)*activ*(1-activ)
        return (np.round(result1,5),np.round(result2,5))