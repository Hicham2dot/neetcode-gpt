import numpy as np
from numpy.typing import NDArray
from typing import List


class Solution:

    def forward(
        self,
        x: NDArray[np.float64],
        weights: List[NDArray[np.float64]],
        biases: List[NDArray[np.float64]]
    ) -> NDArray[np.float64]:

        x = np.array(x, dtype=float)
        weights = [np.array(w, dtype=float) for w in weights]
        biases = [np.array(b, dtype=float) for b in biases]

        result = x

        # Toutes les couches
        for i in range(len(weights)):

            # Couche linéaire
            result = result @ weights[i] + biases[i]

            # ReLU seulement sur les couches cachées
            if i < len(weights) - 1:
                result = np.maximum(0, result)

        return np.round(result, 5)