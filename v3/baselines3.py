"""Round-3 baselines with validation early stopping.
  EASE (Steck 2019), LightGCN (He et al. 2020), SimGCL (Yu et al. 2022), NeuMF (He et al. 2017),
  BPR-MF + PDA popularity deconfounding (Zhang et al. 2021), FOCF value-unfairness MF (Yao & Huang 2017),
  CPFair consumer/provider re-ranking (Naghiaei et al. 2022, greedy solver).
Neural models: trained on train, validation NDCG@10 checked every `eval_every` epochs, best epoch kept
(patience 3 checks); the best epoch count is reused when retraining on train+validation."""
import numpy as np, torch, torch.nn as nn, torch.nn.functional as F
import scipy.sparse as sp

def _seed(s):
    torch.manual_seed(s); np.random.seed(s)

class EASE:
    def __init__(self, nU, nI, lam=250.0): self.nU, self.nI, self.lam = nU, nI, lam
    def fit(self, train, **kw):
        X = sp.csr_matrix((np.ones(len(train)), (train.user.values, train.item.values)), shape=(self.nU, self.nI))
        X.data[:] = 1.0
        G = (X.T @ X).toarray().astype(np.float64); G[np.diag_indices_from(G)] += self.lam
        P = np.linalg.inv(G); B = -P / np.diag(P); B[np.diag_indices_from(B)] = 0.0
        self.X, self.B = X, B.astype(np.float32); return self
    def score_users(self, users): return np.asarray(self.X[users] @ self.B)

class _Trainer:
    """mixin: epoch loop with early stopping. subclass implements _epoch(), _export()."""
    def fit(self, train, val_fn=None, epochs=None, eval_every=5, patience=3):
        self._setup(train)
        max_ep = epochs or self.max_epochs; best, best_ep, bad, state = -1, 0, 0, None
        for ep in range(1, max_ep + 1):
            self._epoch()
            if val_fn is not None and (ep % eval_every == 0 or ep == max_ep):
                self._export(); v = val_fn(self)
                if v > best: best, best_ep, bad = v, ep, 0; state = self._snapshot()
                else:
                    bad += 1
                    if bad >= patience: break
        if val_fn is not None and state is not None: self._restore(state)
        else: self._export()
        self.best_epoch, self.best_val = (best_ep if val_fn is not None else max_ep), best
        return self
    def _snapshot(self): return {k: v.clone() for k, v in self.m.state_dict().items()}
    def _restore(self, s): self.m.load_state_dict(s); self._export()

def norm_adj(u, i, nU, nI):
    n = nU + nI
    rows = np.concatenate([u, i + nU]); cols = np.concatenate([i + nU, u])
    deg = np.bincount(rows, minlength=n).astype(np.float32)
    dinv = np.zeros_like(deg); dinv[deg > 0] = deg[deg > 0] ** -0.5
    vals = dinv[rows] * dinv[cols]
    return torch.sparse_coo_tensor(torch.tensor(np.vstack([rows, cols])), torch.tensor(vals), (n, n)).coalesce()

class _Emb(nn.Module):
    def __init__(self, n, k): super().__init__(); self.emb = nn.Embedding(n, k); nn.init.xavier_uniform_(self.emb.weight)

class LightGCN(_Trainer):
    """BPR, mean of layer outputs; SimGCL when cl>0: noise eps on each layer, InfoNCE (tau) between two views."""
    def __init__(self, nU, nI, k=64, layers=3, lr=1e-3, reg=1e-4, batch=2048, max_epochs=100, cl=0.0, eps=0.1, tau=0.2, seed=0):
        _seed(seed); self.nU, self.nI, self.layers = nU, nI, layers
        self.m = _Emb(nU + nI, k); self.lr, self.reg, self.batch, self.max_epochs = lr, reg, batch, max_epochs
        self.cl, self.eps, self.tau = cl, eps, tau
    def _setup(self, train):
        self.u, self.i = torch.tensor(train.user.values), torch.tensor(train.item.values)
        self.A = norm_adj(train.user.values, train.item.values, self.nU, self.nI)
        self.opt = torch.optim.Adam(self.m.parameters(), lr=self.lr)
    def _prop(self, perturb=False):
        e = self.m.emb.weight; outs = [] if (perturb or self.cl > 0) else [e]
        for _ in range(self.layers):
            e = torch.sparse.mm(self.A, e)
            if perturb:
                noise = F.normalize(torch.rand_like(e), dim=1) * self.eps
                e = e + torch.sign(e) * noise
            outs.append(e)
        e = torch.stack(outs, 1).mean(1); return e[:self.nU], e[self.nU:]
    def _epoch(self):
        perm = torch.randperm(len(self.u))
        for s in range(0, len(perm), self.batch):
            b = perm[s:s + self.batch]; ub, pb = self.u[b], self.i[b]
            nb = torch.randint(0, self.nI, (len(b),))
            U, V = self._prop()
            x = (U[ub] * V[pb]).sum(1) - (U[ub] * V[nb]).sum(1)
            e0 = self.m.emb.weight
            reg = (e0[ub] ** 2).sum() + (e0[self.nU + pb] ** 2).sum() + (e0[self.nU + nb] ** 2).sum()
            loss = -F.logsigmoid(x).mean() + self.reg * reg / len(b)
            if self.cl > 0:
                U1, V1 = self._prop(True); U2, V2 = self._prop(True)
                uu, ii = torch.unique(ub), torch.unique(pb)
                loss = loss + self.cl * (self._infonce(U1[uu], U2[uu]) + self._infonce(V1[ii], V2[ii]))
            self.opt.zero_grad(); loss.backward(); self.opt.step()
    def _infonce(self, a, b):
        a, b = F.normalize(a, dim=1), F.normalize(b, dim=1)
        logits = a @ b.T / self.tau
        return F.cross_entropy(logits, torch.arange(len(a)))
    @torch.no_grad()
    def _export(self):
        self.m.eval(); U, V = self._prop(); self.U, self.V = U.numpy(), V.numpy(); self.m.train()
    def score_users(self, users): return self.U[users] @ self.V.T

class _NeuMFNet(nn.Module):
    def __init__(self, nU, nI, k):
        super().__init__()
        self.ug, self.ig, self.um, self.im = nn.Embedding(nU, k), nn.Embedding(nI, k), nn.Embedding(nU, k), nn.Embedding(nI, k)
        for e in (self.ug, self.ig, self.um, self.im): nn.init.normal_(e.weight, std=0.01)
        self.mlp = nn.Sequential(nn.Linear(2 * k, 2 * k), nn.ReLU(), nn.Linear(2 * k, k), nn.ReLU(), nn.Linear(k, k // 2), nn.ReLU())
        self.out = nn.Linear(k + k // 2, 1)
    def forward(self, u, i):
        return self.out(torch.cat([self.ug(u) * self.ig(i), self.mlp(torch.cat([self.um(u), self.im(i)], -1))], -1)).squeeze(-1)

class NeuMF(_Trainer):
    def __init__(self, nU, nI, k=32, lr=1e-3, wd=0.0, neg=4, batch=4096, max_epochs=60, seed=0):
        _seed(seed); self.nU, self.nI = nU, nI; self.m = _NeuMFNet(nU, nI, k)
        self.lr, self.wd, self.neg, self.batch, self.max_epochs = lr, wd, neg, batch, max_epochs
    def _setup(self, train):
        self.u, self.i = torch.tensor(train.user.values), torch.tensor(train.item.values)
        self.opt = torch.optim.Adam(self.m.parameters(), lr=self.lr, weight_decay=self.wd)
    def _epoch(self):
        nu = self.u.repeat(self.neg); ni = torch.randint(0, self.nI, (len(nu),))
        uu, ii = torch.cat([self.u, nu]), torch.cat([self.i, ni])
        yy = torch.cat([torch.ones(len(self.u)), torch.zeros(len(nu))])
        perm = torch.randperm(len(uu))
        for s in range(0, len(perm), self.batch):
            b = perm[s:s + self.batch]
            loss = F.binary_cross_entropy_with_logits(self.m(uu[b], ii[b]), yy[b])
            self.opt.zero_grad(); loss.backward(); self.opt.step()
    def _export(self): pass
    @torch.no_grad()
    def score_users(self, users):
        self.m.eval(); out = np.empty((len(users), self.nI), np.float32); items = torch.arange(self.nI)
        for j, u in enumerate(users): out[j] = self.m(torch.full((self.nI,), int(u)), items).numpy()
        self.m.train(); return out

class _MFNet(nn.Module):
    def __init__(self, nU, nI, k, bias=False):
        super().__init__(); self.P, self.Q = nn.Embedding(nU, k), nn.Embedding(nI, k)
        nn.init.normal_(self.P.weight, std=0.1); nn.init.normal_(self.Q.weight, std=0.1)
        self.bias = bias
        if bias: self.bu, self.bi = nn.Embedding(nU, 1), nn.Embedding(nI, 1); nn.init.zeros_(self.bu.weight); nn.init.zeros_(self.bi.weight)
    def forward(self, u, i):
        s = (self.P(u) * self.Q(i)).sum(1)
        if self.bias: s = s + self.bu(u).squeeze(-1) + self.bi(i).squeeze(-1)
        return s

class PDA(_Trainer):
    """BPR-MF with popularity deconfounding (Zhang et al. 2021): training score ELU'(f) * pop_i^gamma,
    ranking by the deconfounded score f (PD). gamma=0 gives plain BPR-MF."""
    def __init__(self, nU, nI, k=64, lr=1e-3, reg=1e-4, gamma=0.1, batch=2048, max_epochs=100, seed=0):
        _seed(seed); self.nU, self.nI = nU, nI; self.m = _MFNet(nU, nI, k)
        self.lr, self.reg, self.gamma, self.batch, self.max_epochs = lr, reg, gamma, batch, max_epochs
    def _setup(self, train):
        self.u, self.i = torch.tensor(train.user.values), torch.tensor(train.item.values)
        c = np.bincount(train.item.values, minlength=self.nI).astype(np.float32)
        p = c / c.max(); p[p == 0] = p[p > 0].min()
        self.popg = torch.tensor(p) ** self.gamma
        self.opt = torch.optim.Adam(self.m.parameters(), lr=self.lr)
    def _epoch(self):
        perm = torch.randperm(len(self.u))
        for s in range(0, len(perm), self.batch):
            b = perm[s:s + self.batch]; ub, pb = self.u[b], self.i[b]; nb = torch.randint(0, self.nI, (len(b),))
            sp_ = (F.elu(self.m(ub, pb)) + 1) * self.popg[pb]; sn = (F.elu(self.m(ub, nb)) + 1) * self.popg[nb]
            reg = (self.m.P(ub) ** 2).sum() + (self.m.Q(pb) ** 2).sum() + (self.m.Q(nb) ** 2).sum()
            loss = -torch.log(torch.sigmoid(sp_ - sn) + 1e-10).mean() + self.reg * reg / len(b)
            self.opt.zero_grad(); loss.backward(); self.opt.step()
    @torch.no_grad()
    def _export(self): self.U, self.V = self.m.P.weight.numpy().copy(), self.m.Q.weight.numpy().copy()
    def score_users(self, users): return self.U[users] @ self.V.T

class FOCF:
    """Yao & Huang (2017) fairness-regularised MF. The biased MF objective of the MF baseline
    (sum of squared errors + lam * squared norms, same lam and k) plus w * |T| * U_val, where the smoothed
    value unfairness is U_val = mean_j ((E_g[y_hat - r]_j) - (E_~g[y_hat - r]_j))^2 over items rated by both
    active (g) and inactive users. Initialised from the fitted MF solution and optimised with full-batch Adam."""
    def __init__(self, nU, nI, ug, init=None, lam=10.0, w=0.0, lr=1e-3, epochs=150, seed=0, **kw):
        _seed(seed); self.nU, self.nI, self.ug = nU, nI, torch.tensor(ug)
        self.init, self.lam, self.w, self.lr, self.epochs = init, lam, w, lr, epochs
    def fit(self, train, **kw):
        b = self.init
        k = b.U.shape[1]
        self.m = _MFNet(self.nU, self.nI, k, bias=True)
        with torch.no_grad():
            self.m.P.weight.copy_(torch.tensor(b.U, dtype=torch.float32)); self.m.Q.weight.copy_(torch.tensor(b.V, dtype=torch.float32))
            self.m.bu.weight.copy_(torch.tensor(b.bu[:, None], dtype=torch.float32)); self.m.bi.weight.copy_(torch.tensor(b.bi[:, None], dtype=torch.float32))
        self.mu = b.mu
        u, i = torch.tensor(train.user.values), torch.tensor(train.item.values)
        r = torch.tensor(train.rating.values, dtype=torch.float32)
        g = self.ug[u].float(); n = len(r)
        cnt1 = torch.zeros(self.nI).index_add_(0, i, g); cnt0 = torch.zeros(self.nI).index_add_(0, i, 1 - g)
        both = (cnt1 > 0) & (cnt0 > 0)
        opt = torch.optim.Adam(self.m.parameters(), lr=self.lr)
        if self.w > 0:
            for _ in range(self.epochs):
                e = self.mu + self.m(u, i) - r
                reg = sum((p ** 2).sum() for p in self.m.parameters())
                d1 = torch.zeros(self.nI).index_add_(0, i, e * g) / cnt1.clamp(min=1)
                d0 = torch.zeros(self.nI).index_add_(0, i, e * (1 - g)) / cnt0.clamp(min=1)
                loss = (e ** 2).sum() + self.lam * reg + self.w * n * ((d1 - d0)[both] ** 2).mean()
                opt.zero_grad(); (loss / n).backward(); opt.step()
        with torch.no_grad():
            self.P, self.Q = self.m.P.weight.numpy().copy(), self.m.Q.weight.numpy().copy()
            self.bu, self.bi = self.m.bu.weight.numpy()[:, 0].copy(), self.m.bi.weight.numpy()[:, 0].copy()
        return self
    def predict(self, users, items):
        return self.mu + np.einsum("ij,ij->i", self.P[users], self.Q[items]) + self.bu[users] + self.bi[items]
    def score_users(self, users):
        return self.mu + self.P[users] @ self.Q.T + self.bu[users][:, None] + self.bi[None, :]

def cpfair_rerank(score_fn, users, seen, ug, ig, K=10, cand=100, lam_c=0.5, lam_p=0.5, batch=512):
    """CPFair (Naghiaei et al. 2022), greedy solver of its relaxed objective:
    maximise sum of normalised relevance - lam_c * consumer deviation - lam_p * provider deviation.
    Consumer side: candidate relevance for inactive (disadvantaged) users is boosted by lam_c times the
    current gap between mean list relevance of active and inactive users; provider side: long-tail items
    receive a bonus lam_p * (target share - current long-tail share) with target 0.5 (equal exposure)."""
    S_all = {}
    out = np.empty((len(users), K), dtype=int); top, rel = [], []
    for s in range(0, len(users), batch):
        ub = users[s:s + batch]; S = score_fn(ub).astype(float)
        for j, u in enumerate(ub): S[j, seen[u]] = -np.inf
        t = np.argpartition(-S, cand, axis=1)[:, :cand]
        for j in range(len(ub)):
            sc = S[j, t[j]]; sc = (sc - sc.min()) / (sc.max() - sc.min() + 1e-12)
            top.append(t[j]); rel.append(sc)
    # baseline list relevance per user (top-K of base scores) for consumer gap
    base = np.array([np.sort(r)[-K:].mean() for r in rel]); g = ug[users]
    gap = base[g == 1].mean() - base[g == 0].mean() if (g == 0).any() and (g == 1).any() else 0.0
    lt_slots, tot_slots = 0, 0
    for j, u in enumerate(users):
        c, sc = top[j], rel[j].copy()
        boost = lam_c * max(gap, 0) if g[j] == 0 else 0.0
        chosen = []
        avail = np.ones(len(c), bool)
        for _ in range(K):
            lt_share = lt_slots / max(tot_slots, 1)
            bonus = lam_p * (0.5 - lt_share) * (ig[c] == 0)
            v = np.where(avail, sc * (1 + boost) + bonus, -np.inf)
            b = int(np.argmax(v)); chosen.append(c[b]); avail[b] = False
            lt_slots += int(ig[c[b]] == 0); tot_slots += 1
        out[j] = chosen
    return out
