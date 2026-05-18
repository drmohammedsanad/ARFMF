"""
Standard Matrix Factorization (MF)
Implements a basic SGD-based MF model for explicit and implicit feedback.
"""

import numpy as np


class MF:
    def __init__(self, n_users, n_items, k=20, lr=0.01, reg=0.1, epochs=30):
        # Latent factor matrices
        self.U = 0.1 * np.random.randn(n_users, k)
        self.V = 0.1 * np.random.randn(n_items, k)

        # Learning parameters
        self.lr = lr
        self.reg = reg
        self.epochs = epochs

    def train(self, data):
        """
        Train MF using stochastic gradient descent.
        data: list of (user, item, rating)
        """
        for _ in range(self.epochs):
            for u, i, r in data:
                error = r - self.U[u] @ self.V[i]

                # Gradient updates
                self.U[u] += self.lr * (error * self.V[i] - self.reg * self.U[u])
                self.V[i] += self.lr * (error * self.U[u] - self.reg * self.V[i])

    def predict(self, user, item):
        """Predict rating or preference score."""
        return self.U[user] @ self.V[item]