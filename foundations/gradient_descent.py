class Solution:
    def get_minimizer(self, iterations: int, learning_rate: float, init: int) -> float:

        # Initialisation
        x = init

        # Gradient Descent
        for i in range(iterations):
            # dérivée de f(x) = x²
            gradient = 2 * x

            # mise à jour
            x = x - learning_rate * gradient

        # Arrondir à 5 décimales
        return round(x, 5)