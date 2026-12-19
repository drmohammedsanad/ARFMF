"""Disparity monitors for the adaptive (dual-ascent) weights. Computed on the validation split."""
import numpy as np
from metrics import topk_lists
from common import cond_exposure_gap

def user_cal_gap(val, ug):
    """signed validation-error gap between active and inactive users and its standard error"""
    u, i, r = val["user"].values, val["item"].values, val["rating"].values
    g = ug[u]
    def fn(m):
        e = m.predict(u, i) - r
        return abs(e[g == 1].mean() - e[g == 0].mean())
    def se(m):
        e = m.predict(u, i) - r
        return np.sqrt(e[g == 1].var() / (g == 1).sum() + e[g == 0].var() / (g == 0).sum())
    return fn, se

def item_cexp(users, seen, ig, istrata, nI, K=10, max_users=1500, seed=0, relevant=None):
    """returns fn(m) -> CExpGap on a validation user sample; fn.ndcg holds the NDCG@K of the last call"""
    rng = np.random.RandomState(seed)
    us = users if len(users) <= max_users else np.sort(rng.choice(users, max_users, replace=False))
    disc = 1.0 / np.log2(np.arange(2, K + 2))
    def fn(m):
        tk = topk_lists(m.score_users, us, seen, nI, K)
        if relevant is not None:
            nd = [(np.isin(tk[j], relevant[u]) * disc).sum() / disc[:min(len(relevant[u]), K)].sum() for j, u in enumerate(us)]
            fn.ndcg = float(np.mean(nd))
        return cond_exposure_gap(tk, ig, istrata)
    fn.ndcg = None
    return fn

def user_ugap(users, seen, relevant, ug, ig, nI, K=10):
    from metrics import ranking_and_fairness
    def fn(m):
        return ranking_and_fairness(m.score_users, users, seen, relevant, ug, ig, nI, K)[0]["UGap"]
    def se(m):
        # standard error of the active-inactive mean NDCG difference
        from metrics import topk_lists
        tk = topk_lists(m.score_users, users, seen, nI, K)
        disc = 1.0 / np.log2(np.arange(2, K + 2)); nd = np.zeros(len(users))
        for j, u in enumerate(users):
            hits = np.isin(tk[j], relevant[u]); nd[j] = (hits * disc).sum() / disc[:min(len(relevant[u]), K)].sum()
        g = ug[users]
        return float(np.sqrt(nd[g == 1].var() / (g == 1).sum() + nd[g == 0].var() / (g == 0).sum()))
    return fn, se
