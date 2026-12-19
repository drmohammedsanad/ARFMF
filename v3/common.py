import os, sys
HERE = os.path.dirname(os.path.abspath(__file__))
V2 = os.environ.get("ARFMF_V2", os.path.join(HERE, "..", "ARFMF", "v2") if os.path.exists(os.path.join(HERE, "..", "ARFMF", "v2")) else os.path.join(HERE, "..", "v2"))
DATA = os.environ.get("ARFMF_DATA", os.path.join(HERE, "..", "ARFMF", "data") if os.path.exists(os.path.join(HERE, "..", "ARFMF", "data")) else os.path.join(HERE, "..", "data"))
sys.path.insert(0, V2)
import numpy as np, pandas as pd
import data as D

def value_strata(train, n, key, nbins=5, kappa=5.0, implicit=False):
    """Quantile strata of the *value* of each user/item: shrunk mean rating (explicit) or mean log plays (implicit)."""
    x = np.log1p(train["rating"].values) if implicit else train["rating"].values.astype(float)
    g = pd.DataFrame({"k": train[key].values, "x": x}).groupby("k")["x"].agg(["sum", "count"])
    m = x.mean()
    val = np.full(n, m)
    val[g.index.values] = (g["sum"].values + kappa * m) / (g["count"].values + kappa)
    qs = np.quantile(val, np.linspace(0, 1, nbins + 1)[1:-1])
    return np.searchsorted(qs, val, side="right"), val

def level_metrics(model, test, ug, ig, us, is_):
    """Rating-level fairness that separates amount (activity/popularity) from value.
    SP     : |mean pred active - mean pred inactive|            (confounds amount and value)
    CSP    : SP computed within user value strata, averaged by stratum size (amount only)
    CalGap : |mean signed error active - inactive|             (Yao & Huang value-unfairness, pair level)
    ICalGap: |mean signed error popular - long-tail items|"""
    u, i, r = test["user"].values, test["item"].values, test["rating"].values
    p = model.predict(u, i); e = p - r
    g, h = ug[u], ig[i]
    out = {"SP": abs(p[g == 1].mean() - p[g == 0].mean()),
           "CalGap": abs(e[g == 1].mean() - e[g == 0].mean()),
           "ICalGap": abs(e[h == 1].mean() - e[h == 0].mean())}
    st = us[u]; tot, acc = 0, 0.0
    for s in np.unique(st):
        m = st == s
        if (g[m] == 1).any() and (g[m] == 0).any():
            acc += m.sum() * abs(p[m & (g == 1)].mean() - p[m & (g == 0)].mean()); tot += m.sum()
    out["CSP"] = acc / max(tot, 1)
    st = is_[i]; tot, acc = 0, 0.0
    for s in np.unique(st):
        m = st == s
        if (h[m] == 1).any() and (h[m] == 0).any():
            acc += m.sum() * abs(p[m & (h == 1)].mean() - p[m & (h == 0)].mean()); tot += m.sum()
    out["ICSP"] = acc / max(tot, 1)
    out["ISP"] = abs(p[h == 1].mean() - p[h == 0].mean())
    return out

def yao_huang(model, test, ug):
    """Yao & Huang (2017) value and absolute unfairness between active (g) and inactive users, per item."""
    u, i, r = test["user"].values, test["item"].values, test["rating"].values
    e = model.predict(u, i) - r; g = ug[u]
    d = pd.DataFrame({"i": i, "g": g, "e": e, "ae": np.abs(e)})
    m = d.groupby(["i", "g"])[["e", "ae"]].mean().unstack("g").dropna()
    val = (m[("e", 1)] - m[("e", 0)]).abs().mean()
    ab = (m[("ae", 1)] - m[("ae", 0)]).abs().mean()
    return {"ValUnf": float(val), "AbsUnf": float(ab)}

def amount_slope(model, test, train, n, key):
    """Dependence of mean signed test error on log amount: OLS slope of per-user (per-item) mean signed
    error on log(1 + #training interactions). 0 = errors do not depend on amount."""
    e = model.predict(test["user"].values, test["item"].values) - test["rating"].values
    me = pd.Series(e).groupby(test[key].values).mean()
    cnt = np.bincount(train[key].values, minlength=n)
    x = np.log1p(cnt[me.index.values]); y = me.values
    return float(np.polyfit(x, y, 1)[0])

def cond_exposure_gap(topk, ig, istrata):
    """Amount-only exposure disparity: within each item value stratum, |share of top-K slots given to
    popular items - share of popular items in the stratum|, weighted by stratum slots. 0 = within a value
    level, exposure does not depend on how many interactions an item has."""
    flat = topk.ravel(); st = istrata[flat]; pop = ig[flat]
    tot, acc = 0, 0.0
    for s in np.unique(istrata):
        m = st == s
        if m.sum() == 0: continue
        base = ig[istrata == s].mean()
        acc += m.sum() * abs(pop[m].mean() - base); tot += m.sum()
    return acc / max(tot, 1)


def load(ds):
    """ml100k / ml1m from the original files; lastfm from the exported 5,000-user sample (same as the paper)."""
    if ds == 'ml100k': return D.reindex(D.load_ml100k(os.path.join(DATA, 'ml-100k', 'u.data')))
    if ds == 'ml1m': return D.reindex(D.load_ml1m(os.path.join(DATA, 'ml-1m', 'ratings.dat')))
    for p in [os.path.join(DATA, 'lastfm_5k_sample.csv'), os.path.join(DATA, 'lastfm', 'lastfm_5k_sample.csv')]:
        if os.path.exists(p): return D.reindex(pd.read_csv(p))
    raise FileNotFoundError('lastfm_5k_sample.csv')
