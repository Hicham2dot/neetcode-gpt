import numpy as np
from numpy.typing import NDArray


class Solution:
    
    def sigmoid(self, z: NDArray[np.float64]) -> NDArray[np.float64]:
        # z is a 1D NumPy array
        # Formula: 1 / (1 + e^(-z))
        # return np.round(your_answer, 5)
        n=len(z)
        result=np.zeros(n)
        for i in range (n):
            result[i] = 1 / (1 + np.exp(-z[i]))

        return np.round(result, 5)


    def relu(self, z: NDArray[np.float64]) -> NDArray[np.float64]:
        # z is a 1D NumPy array
        # Formula: max(0, z) element-wise
        n=len(z)
        result=np.zeros(n)
        for i in range (n):
            if z[i]<0:
                result[i]=0
            else:
                result[i]=z[i]
        return np.round(result,5)
