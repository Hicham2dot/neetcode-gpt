import numpy as np
from numpy.typing import NDArray


class Solution:

    def softmax(self, z: NDArray[np.float64]) -> NDArray[np.float64]:
        # z is a 1D NumPy array of logits
        # Hint: subtract max(z) for numerical stability before computing exp
        # return np.round(your_answer, 4)
        z_max=max(z)
        n=len(z)
        result=np.zeros(n)
        total=0
        for j in range (n):
            total+=np.exp(z[j]-z_max)
        for i in range (n):
            result[i]=np.exp(z[i]-z_max)/total
        return np.round(result,4)
