import numpy as np
from typing import List


class Solution:
    def forward_and_backward(
        self,
        x: List[float],
        W1: List[List[float]],
        b1: List[float],
        W2: List[List[float]],
        b2: List[float],
        y_true: List[float],
    ) -> dict:
        # Convert inputs to NumPy arrays
        x = np.array(x, dtype=float)
        W1 = np.array(W1, dtype=float)
        b1 = np.array(b1, dtype=float)
        W2 = np.array(W2, dtype=float)
        b2 = np.array(b2, dtype=float)
        y_true = np.array(y_true, dtype=float)

        # ----------------
        # Forward pass
        # ----------------

        # Linear layer 1
        z1 = W1 @ x + b1

        # ReLU activation
        a1 = np.maximum(0, z1)

        # Linear layer 2
        z2 = W2 @ a1 + b2

        # MSE loss
        loss = np.mean((z2 - y_true) ** 2)

        # ----------------
        # Backward pass
        # ----------------

        # Gradient with respect to output
        n = y_true.size
        dz2 = 2 * (z2 - y_true) / n

        # Gradients for layer 2
        dW2 = np.outer(dz2, a1)
        db2 = dz2.copy()

        # Gradient flowing back through W2
        da1 = W2.T @ dz2

        # ReLU derivative: 1 where z1 > 0, otherwise 0
        relu_mask = (z1 > 0).astype(float)
        dz1 = da1 * relu_mask

        # Gradients for layer 1
        dW1 = np.outer(dz1, x)
        db1 = dz1.copy()

        # Round every returned value to four decimal places
        return {
            "loss": round(float(loss), 4),
            "dW1": np.round(dW1, 4).tolist(),
            "db1": np.round(db1, 4).tolist(),
            "dW2": np.round(dW2, 4).tolist(),
            "db2": np.round(db2, 4).tolist(),
        }