"""AR-FMF (round 3): biased ALS matrix factorisation with value-stratified score-level regularisers
and optional adaptive (dual-ascent) weights.

Prediction: r_hat = mu + b_u + b_i + u_u.v_i   (explicit);  u_u.v_i (implicit, Hu et al. 2008)
Augmented vectors: x_u = [u_u, b_u, 1],  y_i = [v_i, 1, b_i]  =>  r_hat - mu = x_u . y_i
Score level of user u (mean prediction over items):  s_u = x_u . y_bar
Score level of item i for the average user:          t_i = y_i . x_bar

Fairness regularisers (mode):
  "global": L_U = sum_u (s_u - mean_u s)^2      (round-2 AR-FMF: pulls all levels to one average)
  "strat" : L_U = sum_u (s_u - mean_{u' in S(u)} s_u')^2, where S(u) = users with similar *rating value*
            (quantile stratum of their mean observed rating). Equalises levels across *amount* of data
            within a value stratum, preserves genuine differences in rating value between strata.
  Items analogously with item strata (mean rating / mean play intensity).
Adaptive weights: if eps_u (eps_i) is given, alpha (beta) are updated after every ALS iteration by
  multiplicative dual ascent  w <- w * exp(eta * (D / eps - 1)), clipped to [0, w_max] (starting at w0),
  where D is the training disparity the term controls (gap in mean residual between activity groups
  within value strata, or exposure share gap for items). If D stays below eps, the weight decays to 0.
"""
import numpy as np
import scipy.sparse as sp


def strat_means(x, strata):
    S = strata.max() + 1
    tot = np.bincount(strata, weights=x, minlength=S)
    cnt = np.bincount(strata, minlength=S)
    return (tot / np.maximum(cnt, 1))[strata]


class ARFMF3:
    def __init__(self, nU, nI, k=20, lam=10.0, alpha=0.0, beta=0.0, iters=15, implicit=False, conf_a=10.0,
                 seed=0, mode="strat", ustrata=None, istrata=None, bias=True, lam_b=None, kappa=0.0):
        self.nU, self.nI, self.k = nU, nI, k
        self.lam, self.alpha, self.beta, self.iters = lam, alpha, beta, iters
        self.implicit, self.conf_a, self.mode = implicit, conf_a, mode
        self.bias = bias and not implicit
        self.lam_b = lam if lam_b is None else lam_b
        self.kappa = kappa
        self.us = np.zeros(nU, int) if ustrata is None else np.asarray(ustrata)
        self.is_ = np.zeros(nI, int) if istrata is None else np.asarray(istrata)
        rng = np.random.RandomState(seed)
        self.U = 0.1 * rng.randn(nU, k); self.V = 0.1 * rng.randn(nI, k)
        self.bu = np.zeros(nU); self.bi = np.zeros(nI); self.mu = 0.0
        self.trace = []

    # augmented matrices
    def X(self):
        return np.hstack([self.U, self.bu[:, None], np.ones((self.nU, 1))]) if self.bias else self.U
    def Y(self):
        return np.hstack([self.V, np.ones((self.nI, 1)), self.bi[:, None]]) if self.bias else self.V

    def fit(self, train, adapt=None, callback=None):
        """adapt: dict(eps_u, eps_i, fn_u, fn_i, eta, w0, wmax) - fn_* return training disparity of the model."""
        u, i, r = train["user"].values, train["item"].values, train["rating"].values.astype(float)
        if self.implicit:
            vals = self.conf_a * np.log1p(r)
            self._ni = np.bincount(i, minlength=self.nI).astype(float); self._nu = np.bincount(u, minlength=self.nU).astype(float)
            self._base = vals
            if getattr(self, "gamma_i", 0) > 0:
                ni = np.bincount(i, minlength=self.nI).astype(float)
                vals = vals * (ni[i] / np.median(ni[ni > 0])) ** (-self.gamma_i)
            if getattr(self, "gamma_u", 0) > 0:
                nu_ = np.bincount(u, minlength=self.nU).astype(float)
                vals = vals * (nu_[u] / np.median(nu_[nu_ > 0])) ** (-self.gamma_u)
        else:
            self.mu = r.mean(); vals = r - self.mu
        self.u_idx, self.i_idx, self.vals = u, i, vals
        R = sp.csr_matrix((vals, (u, i)), shape=(self.nU, self.nI)); RT = R.T.tocsr()
        if adapt and not self.implicit:
            if adapt.get("eps_u") is not None: self.alpha = adapt.get("w0", 1.0)
            if adapt.get("eps_i") is not None: self.beta = adapt.get("w0", 1.0)
        for it in range(self.iters):
            lev = getattr(self, '_levelreg', False)
            if self.implicit and not lev and (self.alpha > 0 or self.beta > 0 or adapt):
                v = self._base * (self._ni[i] / np.median(self._ni[self._ni > 0])) ** (-self.beta) \
                               * (self._nu[u] / np.median(self._nu[self._nu > 0])) ** (-self.alpha)
                R = sp.csr_matrix((v, (u, i)), shape=(self.nU, self.nI)); RT = R.T.tocsr()
            wa, wb = self.alpha, self.beta
            if self.implicit and not lev: self.alpha = self.beta = 0.0   # exponents act through the confidences only
            self._half(R, user=True)
            self._half(RT, user=False)
            self.alpha, self.beta = wa, wb
            rec = {"alpha": self.alpha, "beta": self.beta}
            if adapt:
                eta, wmax = adapt.get("eta", 1.0), adapt.get("wmax", 1e5)
                # accuracy floor: validation NDCG on the monitor sample must stay >= acc_floor
                Di = adapt["fn_i"](self) if adapt.get("eps_i") is not None else None
                acc = getattr(adapt.get("fn_i"), "ndcg", None)
                violated = adapt.get("acc_floor") is not None and acc is not None and acc < adapt["acc_floor"]
                rec["ndcg"] = acc; rec["acc_violated"] = bool(violated)
                if self.implicit:
                    st = adapt.get("step", 0.05)
                    if adapt.get("eps_u") is not None:
                        D = adapt["fn_u"](self); rec["Du"] = D
                        g = -1.0 if violated else np.sign(D - adapt["eps_u"])
                        self.alpha = float(np.clip(self.alpha + st * g, 0, adapt.get("emax", 1.0)))
                    if Di is not None:
                        rec["Di"] = Di
                        g = -1.0 if violated else np.sign(Di - adapt["eps_i"])
                        self.beta = float(np.clip(self.beta + st * g, 0, adapt.get("emax", 1.0)))
                    self.trace.append(rec); continue
                if adapt.get("eps_u") is not None:
                    D = adapt["fn_u"](self); rec["Du"] = D
                    z = -1.0 if violated else (D / adapt["eps_u"] - 1)
                    self.alpha = float(np.clip(max(self.alpha, 1e-3) * np.exp(eta * z), 0, wmax))
                    if self.alpha < 1e-2: self.alpha = 0.0
                if Di is not None:
                    rec["Di"] = Di
                    z = -1.0 if violated else (Di / adapt["eps_i"] - 1)
                    self.beta = float(np.clip(max(self.beta, 1e-3) * np.exp(eta * z), 0, wmax))
                    if self.beta < 1e-2: self.beta = 0.0
            self.trace.append(rec)
        return self

    def _half(self, R, user):
        k, b = self.k, self.bias
        if user:
            Y = self.Y(); Xold = self.X(); w = self.alpha; strata = self.us
            free = list(range(k + 1)) if b else list(range(k))          # u_u and b_u are free
            off = self.bi if b else None                                  # fixed part: 1 * b_i
        else:
            Y = self.X(); Xold = self.Y(); w = self.beta; strata = self.is_
            free = list(range(k)) + [k + 1] if b else list(range(k))   # v_i and b_i
            off = self.bu if b else None
        ybar = Y.mean(0)
        # score level of each row: x . ybar ; target = mean level in its stratum (or global)
        if w > 0 and self.mode != "self":
            lev = Xold @ ybar
            tgt = strat_means(lev, strata) if self.mode == "strat" else np.full(len(lev), lev.mean())
        Yf = Y[:, free]
        yb = ybar[free]
        fixed_col = [c for c in range(Y.shape[1]) if c not in free]  # constant-1 column of X (bias case)
        lamv = np.full(len(free), self.lam);
        if b: lamv[-1] = self.lam_b
        L = np.diag(lamv)
        YtY = Yf.T @ Yf if self.implicit else None
        out = np.empty((R.shape[0], len(free)))
        for row in range(R.shape[0]):
            s, e = R.indptr[row], R.indptr[row + 1]
            idx, val = R.indices[s:e], R.data[s:e]
            Yr = Yf[idx]
            if self.implicit:
                A = YtY + (Yr.T * val) @ Yr; rhs = Yr.T @ (1.0 + val)
            else:
                t = val - (off[idx] if b else 0.0)
                A = Yr.T @ Yr; rhs = Yr.T @ t
            A = A + L
            if w > 0 and self.mode == "self":
                # per-row calibration: mean prediction over own observed entries = mean observed value
                if e > s:
                    yr = Y[idx].mean(0); ybf = yr[free]
                    const = (yr[fixed_col].sum() if b else 0.0)
                    A = A + w * np.outer(ybf, ybf)
                    rhs = rhs + w * (val.sum() / (len(val) + self.kappa) - const) * ybf
            elif w > 0:
                # level = xf . yb + const, const = contribution of fixed column(s)
                const = (ybar[fixed_col].sum() if b else 0.0)
                A = A + w * np.outer(yb, yb)
                rhs = rhs + w * (tgt[row] - const) * yb
            out[row] = np.linalg.solve(A, rhs)
        if user:
            self.U = out[:, :k]
            if b: self.bu = out[:, k]
        else:
            self.V = out[:, :k]
            if b: self.bi = out[:, k]

    def predict(self, users, items):
        p = self.mu + np.einsum("ij,ij->i", self.U[users], self.V[items])
        if self.bias: p = p + self.bu[users] + self.bi[items]
        return p

    def score_users(self, users):
        S = self.mu + self.U[users] @ self.V.T
        if self.bias: S = S + self.bu[users][:, None] + self.bi[None, :]
        return S
