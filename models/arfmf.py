"""
AR-FMF: Adaptive Regularized Fair Matrix Factorization

This model extends standard Matrix Factorization by introducing
explicit user-side fairness regularization controlled by alpha.

Unlike FairMF (which conceptually uses a generic gamma),
AR-FMF makes the fairness control explicit and interpretable,
aligning directly with the paper formulation.
"""

import numpy as np
from collections import defaultdict
from .mf import MF


class ARFMF(MF):
    def __init__(
        self,
        n_users,
        n_items,
        user_groups,
        k=20,
        lr=0.01,
        reg=0.1,
        epochs=30,
        alpha=0.05
    ):
        """
        Parameters
        ----------
        n_users : int
            Number of users
        n_items : int
            Number of items
        user_groups : dict
            Mapping user -> group (e.g., active / inactive)
        k : int
            Latent dimension
        lr : float
            Learning rate
        reg : float
            L2 regularization coefficient
        epochs : int
            Number of training epochs
        alpha : float
            User-side fairness regularization strength
        """
        super().__init__(n_users, n_items, k, lr, reg, epochs)
        self.user_groups = user_groups
        self.alpha = alpha

    def train(self, data):
        """
        Train AR-FMF using SGD with adaptive fairness regularization.

        The fairness term penalizes deviation from group-level
        latent centroids.
        """
        for _ in range(self.epochs):
            centroids = self._compute_user_centroids()

            for u, i, r in data:
                error = r - self.U[u] @ self.V[i]
                group = self.user_groups[u]

                # User update with fairness regularization
                self.U[u] += self.lr * (
                    error * self.V[i]
                    - self.reg * self.U[u]
                    - self.alpha * (self.U[u] - centroids[group])
                )

                # Item update (unchanged MF update)
                self.V[i] += self.lr * (
                    error * self.U[u]
                    - self.reg * self.V[i]
                )

    def _compute_user_centroids(self):
        """
        Compute latent centroids for each user group.
        """
        buckets = defaultdict(list)
        for u, g in self.user_groups.items():
            buckets[g].append(self.U[u])

        return {g: np.mean(v, axis=0) for g, v in buckets.items()}