"""
FairMF: Fairness-Aware Matrix Factorization
Applies a single group-level regularization on user latent factors.
"""

import numpy as np
from collections import defaultdict
from .mf import MF


class FairMF(MF):
    def __init__(self, n_users, n_items, user_groups, gamma=0.1, **kwargs):
        super().__init__(n_users, n_items, **kwargs)
        self.user_groups = user_groups
        self.gamma = gamma

    def train(self, data):
        for _ in range(self.epochs):
            centroids = self._compute_user_centroids()

            for u, i, r in data:
                error = r - self.U[u] @ self.V[i]
                group = self.user_groups[u]

                self.U[u] += self.lr * (
                    error * self.V[i]
                    - self.reg * self.U[u]
                    - self.gamma * (self.U[u] - centroids[group])
                )

                self.V[i] += self.lr * (error * self.U[u] - self.reg * self.V[i])

    def _compute_user_centroids(self):
        """Compute latent-space centroids per user group."""
        buckets = defaultdict(list)
        for u, g in self.user_groups.items():
            buckets[g].append(self.U[u])
        return {g: np.mean(v, axis=0) for g, v in buckets.items()}