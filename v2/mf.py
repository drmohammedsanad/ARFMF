"""MF, FairMF and AR-FMF solved by alternating least squares (Algorithm 1).

Explicit feedback (ratings centred by the global mean m):
  L = sum_(u,i) (r_ui - m - u_u.v_i)^2 + lam * (sum_u n_u||u_u||^2 + sum_i n_i||v_i||^2)      [ALS-WR weighting]
      + alpha * L_U + beta * L_I

mode="centroid" (round-1 formulation, kept as ablation):
  L_U = sum_u n_u ||u_u - mu_g(u)||^2 ,  L_I = sum_i n_i ||v_i - nu_h(i)||^2
mode="parity" (revised AR-FMF): score-parity regularizers anchored at global centroids
  L_U = sum_u n_u ( v_bar.(u_u - mu_bar) )^2   -> equalises each user's expected score level
  L_I = sum_i n_i ( u_bar.(v_i - nu_bar) )^2   -> equalises each item's score for the average user
  (u_bar/mu_bar: mean user vector, v_bar/nu_bar: mean item vector, refreshed every iteration)
  Both are quadratic in the block being updated, so the closed-form ALS update is kept:
     u_u = (V_u^T V_u + n_u(lam I + alpha v_bar v_bar^T))^-1 (V_u^T r_u + n_u alpha (v_bar.mu_bar) v_bar)

MF = alpha = beta = 0 ; FairMF = single user-side centroid regulariser (Kamishima-style group term).
Implicit feedback uses the confidence-weighted loss of Hu et al. (2008).
"""
import numpy as np
import scipy.sparse as sp


def _centroids(X, groups, n_groups):
    return np.stack([X[groups == g].mean(0) if np.any(groups == g) else np.zeros(X.shape[1])
                     for g in range(n_groups)])


class ARFMF:
    def __init__(self, n_users, n_items, user_groups, item_groups, k=20, lam=0.05,
                 alpha=0.0, beta=0.0, iters=15, implicit=False, conf_a=10.0, seed=0, mode="parity", weighted=False):
        self.nu, self.ni, self.k = n_users, n_items, k
        self.ug, self.ig = np.asarray(user_groups), np.asarray(item_groups)
        self.lam, self.alpha, self.beta, self.mode, self.weighted = lam, alpha, beta, mode, weighted
        self.iters, self.implicit, self.conf_a = iters, implicit, conf_a
        rng = np.random.RandomState(seed)
        self.U = 0.1 * rng.randn(n_users, k)
        self.V = 0.1 * rng.randn(n_items, k)
        self.mu = 0.0
        self.history = []

    def fit(self, train):
        u, i, r = train["user"].values, train["item"].values, train["rating"].values.astype(float)
        if self.implicit:
            vals = self.conf_a * np.log1p(r)          # c_ui - 1
        else:
            self.mu = r.mean()
            vals = r - self.mu
        R = sp.csr_matrix((vals, (u, i)), shape=(self.nu, self.ni))
        RT = R.T.tocsr()
        self.R = R
        nG, nH = self.ug.max() + 1, self.ig.max() + 1
        for _ in range(self.iters):
            self.U = self._solve(R, self.V, self.alpha, self._reg_terms(self.U, self.V, self.ug, nG, self.alpha))
            self.V = self._solve(RT, self.U, self.beta, self._reg_terms(self.V, self.U, self.ig, nH, self.beta))
            self.history.append(self.objective())
        return self

    def _reg_terms(self, X, Y, groups, n_groups, w):
        """Return (M, T): per-row penalty is w * (x M x - 2 x.T_row) up to constants."""
        k = self.k
        if w == 0:
            return np.zeros((k, k)), np.zeros((X.shape[0], k))
        if self.mode == "centroid":
            return np.eye(k), _centroids(X, groups, n_groups)[groups]
        ybar = Y.mean(0)
        xbar = X.mean(0)
        M = np.outer(ybar, ybar)
        T = np.tile(ybar * (ybar @ xbar), (X.shape[0], 1))
        return M, T

    def _solve(self, R, Y, w, terms):
        M, T = terms
        k = self.k
        X = np.empty((R.shape[0], k))
        eye = np.eye(k)
        YtY = Y.T @ Y if self.implicit else None
        for row in range(R.shape[0]):
            s, e = R.indptr[row], R.indptr[row + 1]
            idx, val = R.indices[s:e], R.data[s:e]
            n = max(e - s, 1) if self.weighted else 1
            Yr = Y[idx]
            if self.implicit:
                A = YtY + (Yr.T * val) @ Yr
                b = Yr.T @ (1.0 + val)
            else:
                A = Yr.T @ Yr
                b = Yr.T @ val
            A = A + n * (self.lam * eye + w * M)
            b = b + n * w * T[row]
            X[row] = np.linalg.solve(A, b)
        return X

    def objective(self):
        if self.implicit:
            return float("nan")
        Rc = self.R.tocoo()
        err = Rc.data - np.einsum("ij,ij->i", self.U[Rc.row], self.V[Rc.col])
        nu_ = np.diff(self.R.indptr) if self.weighted else np.ones(self.nu)
        ni_ = np.bincount(Rc.col, minlength=self.ni) if self.weighted else np.ones(self.ni)
        reg = self.lam * (nu_ @ (self.U ** 2).sum(1) + ni_ @ (self.V ** 2).sum(1))
        if self.mode == "centroid":
            fu = ((self.U - _centroids(self.U, self.ug, self.ug.max() + 1)[self.ug]) ** 2).sum(1)
            fi = ((self.V - _centroids(self.V, self.ig, self.ig.max() + 1)[self.ig]) ** 2).sum(1)
        else:
            vb, ub = self.V.mean(0), self.U.mean(0)
            fu = ((self.U - ub) @ vb) ** 2
            fi = ((self.V - vb) @ ub) ** 2
        return float((err ** 2).sum() + reg + self.alpha * nu_ @ fu + self.beta * ni_ @ fi)

    def predict(self, users, items):
        return self.mu + np.einsum("ij,ij->i", self.U[users], self.V[items])

    def score_users(self, users):
        return self.mu + self.U[users] @ self.V.T
