"""Neural / graph baselines (PyTorch) and a fairness-aware re-ranking baseline.

NeuMF   (He et al., 2017): GMF + MLP. Explicit data: MSE on ratings; implicit: BCE with 4 sampled negatives.
LightGCN (He et al., 2020): 3-layer propagation on normalized user-item graph, BPR loss.
xQuAD-pop (Abdollahpouri et al., 2019): popularity-aware re-ranking of a base model's top-100.
"""
import numpy as np
import torch
import torch.nn as nn


def _seed(seed):
    torch.manual_seed(seed)
    np.random.seed(seed)


class NeuMF(nn.Module):
    def __init__(self, nu, ni, k=32):
        super().__init__()
        self.ug, self.ig = nn.Embedding(nu, k), nn.Embedding(ni, k)
        self.um, self.im = nn.Embedding(nu, k), nn.Embedding(ni, k)
        for e in (self.ug, self.ig, self.um, self.im):
            nn.init.normal_(e.weight, std=0.01)
        self.mlp = nn.Sequential(nn.Linear(2 * k, 64), nn.ReLU(), nn.Linear(64, 32), nn.ReLU(), nn.Linear(32, 16), nn.ReLU())
        self.out = nn.Linear(k + 16, 1)

    def forward(self, u, i):
        g = self.ug(u) * self.ig(i)
        m = self.mlp(torch.cat([self.um(u), self.im(i)], -1))
        return self.out(torch.cat([g, m], -1)).squeeze(-1)


class NeuMFWrapper:
    def __init__(self, nu, ni, implicit, k=32, epochs=20, lr=1e-3, wd=1e-6, batch=1024, seed=0):
        _seed(seed)
        self.m, self.nu, self.ni = NeuMF(nu, ni, k), nu, ni
        self.implicit, self.epochs, self.lr, self.wd, self.batch = implicit, epochs, lr, wd, batch
        self.mu = 0.0

    def fit(self, train):
        u = torch.tensor(train["user"].values)
        i = torch.tensor(train["item"].values)
        r = torch.tensor(train["rating"].values, dtype=torch.float32)
        opt = torch.optim.Adam(self.m.parameters(), lr=self.lr, weight_decay=self.wd)
        if not self.implicit:
            self.mu = float(r.mean())
            y = r - self.mu
        self.m.train()
        for _ in range(self.epochs):
            if self.implicit:
                neg_u = u.repeat(4)
                neg_i = torch.randint(0, self.ni, (len(neg_u),))
                uu, ii = torch.cat([u, neg_u]), torch.cat([i, neg_i])
                yy = torch.cat([torch.ones(len(u)), torch.zeros(len(neg_u))])
                lossf = nn.BCEWithLogitsLoss()
            else:
                uu, ii, yy = u, i, y
                lossf = nn.MSELoss()
            perm = torch.randperm(len(uu))
            for s in range(0, len(uu), self.batch):
                b = perm[s:s + self.batch]
                opt.zero_grad()
                loss = lossf(self.m(uu[b], ii[b]), yy[b])
                loss.backward()
                opt.step()
        self.m.eval()
        return self

    @torch.no_grad()
    def predict(self, users, items):
        return self.mu + self.m(torch.tensor(users), torch.tensor(items)).numpy()

    @torch.no_grad()
    def score_users(self, users):
        out = np.empty((len(users), self.ni), dtype=np.float32)
        items = torch.arange(self.ni)
        for j, u in enumerate(users):
            out[j] = self.m(torch.full((self.ni,), int(u)), items).numpy()
        return out + self.mu


class LightGCN(nn.Module):
    def __init__(self, nu, ni, k=64, layers=3):
        super().__init__()
        self.nu, self.ni, self.layers = nu, ni, layers
        self.emb = nn.Embedding(nu + ni, k)
        nn.init.normal_(self.emb.weight, std=0.1)

    def propagate(self, A):
        e = self.emb.weight
        outs = [e]
        for _ in range(self.layers):
            e = torch.sparse.mm(A, e)
            outs.append(e)
        e = torch.stack(outs, 1).mean(1)
        return e[: self.nu], e[self.nu:]


class LightGCNWrapper:
    def __init__(self, nu, ni, k=64, layers=3, epochs=50, lr=1e-3, reg=1e-4, batch=4096, seed=0):
        _seed(seed)
        self.m = LightGCN(nu, ni, k, layers)
        self.nu, self.ni, self.epochs, self.lr, self.reg, self.batch = nu, ni, epochs, lr, reg, batch

    def _adj(self, u, i):
        n = self.nu + self.ni
        rows = np.concatenate([u, i + self.nu])
        cols = np.concatenate([i + self.nu, u])
        deg = np.bincount(rows, minlength=n).astype(np.float32)
        dinv = np.where(deg > 0, deg ** -0.5, 0.0)
        vals = dinv[rows] * dinv[cols]
        return torch.sparse_coo_tensor(torch.tensor(np.vstack([rows, cols])), torch.tensor(vals, dtype=torch.float32), (n, n)).coalesce()

    def fit(self, train):
        u, i = train["user"].values, train["item"].values
        A = self._adj(u, i)
        ut, it = torch.tensor(u), torch.tensor(i)
        opt = torch.optim.Adam(self.m.parameters(), lr=self.lr)
        for _ in range(self.epochs):
            perm = torch.randperm(len(ut))
            for s in range(0, len(ut), self.batch):
                b = perm[s:s + self.batch]
                ub, pb = ut[b], it[b]
                nb = torch.randint(0, self.ni, (len(b),))
                U, V = self.m.propagate(A)
                x = (U[ub] * V[pb]).sum(1) - (U[ub] * V[nb]).sum(1)
                e0 = self.m.emb.weight
                reg = (e0[ub] ** 2).sum() + (e0[self.nu + pb] ** 2).sum() + (e0[self.nu + nb] ** 2).sum()
                loss = -torch.nn.functional.logsigmoid(x).mean() + self.reg * reg / (2 * len(b))
                opt.zero_grad()
                loss.backward()
                opt.step()
        with torch.no_grad():
            U, V = self.m.propagate(A)
        self.U, self.V = U.numpy(), V.numpy()
        return self

    def score_users(self, users):
        return self.U[users] @ self.V.T

    def predict(self, users, items):
        return np.einsum("ij,ij->i", self.U[users], self.V[items])


def xquad_rerank(score_fn, users, seen, item_groups, profile_pop_share, K=10, lam=0.5, cand=100, batch=512):
    """Binary xQuAD (Abdollahpouri et al., 2019) with categories {popular, long-tail}."""
    out = np.empty((len(users), K), dtype=int)
    for s in range(0, len(users), batch):
        ub = users[s:s + batch]
        S = score_fn(ub).astype(float)
        for j, u in enumerate(ub):
            S[j, seen[u]] = -np.inf
        top = np.argpartition(-S, cand, axis=1)[:, :cand]
        for j, u in enumerate(ub):
            c = top[j]
            sc = S[j, c]
            sc = (sc - sc.min()) / (sc.max() - sc.min() + 1e-12)
            pc = {1: profile_pop_share[u], 0: 1 - profile_pop_share[u]}
            covered = {0: False, 1: False}
            chosen, avail = [], list(range(len(c)))
            for _ in range(K):
                best, bv = None, -np.inf
                for a in avail:
                    g = item_groups[c[a]]
                    v = (1 - lam) * sc[a] + lam * pc[g] * (0.0 if covered[g] else 1.0)
                    if v > bv:
                        best, bv = a, v
                chosen.append(c[best])
                covered[item_groups[c[best]]] = True
                avail.remove(best)
            out[s + j] = chosen
    return out
