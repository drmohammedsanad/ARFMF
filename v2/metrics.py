"""Accuracy, full-ranking and fairness metrics.

RMSE  = sqrt(1/|T| sum (r_ui - r^_ui)^2),  MAE = 1/|T| sum |r_ui - r^_ui|
Recall@K = |top-K(u) ∩ Rel(u)| / |Rel(u)|
NDCG@K   = sum_{p=1..K} 1[item at p ∈ Rel(u)] / log2(p+1)  /  IDCG@K
  Rel(u) = test items of u with rating >= threshold (explicit) or all test items (implicit);
  ranking is over ALL items not seen by u in training (and validation, for the test phase).
Fairness
  SP      = | mean r^_ui over test pairs of active users - same for inactive users |
  UGap    = | mean NDCG@K of active users - mean NDCG@K of inactive users |  (user-oriented fairness, Li et al. 2021)
  ExpGap  = | share of top-K slots given to popular items - share given to long-tail items |
  Gini@K  = Gini coefficient of item exposure counts in all top-K lists (0 = equal exposure)
  Cov@K   = fraction of catalog items appearing in at least one top-K list
"""
import numpy as np


def rmse_mae(model, test):
    p = model.predict(test["user"].values, test["item"].values)
    e = test["rating"].values - p
    return float(np.sqrt(np.mean(e ** 2))), float(np.mean(np.abs(e)))


def topk_lists(score_fn, users, seen, n_items, K=10, batch=1024):
    out = np.empty((len(users), K), dtype=int)
    for s in range(0, len(users), batch):
        ub = users[s:s + batch]
        S = score_fn(ub).astype(float)
        for j, u in enumerate(ub):
            S[j, seen[u]] = -np.inf
        part = np.argpartition(-S, K, axis=1)[:, :K]
        order = np.argsort(-np.take_along_axis(S, part, 1), axis=1)
        out[s:s + batch] = np.take_along_axis(part, order, 1)
    return out


def ranking_and_fairness(score_fn, users, seen, relevant, user_groups, item_groups, n_items,
                         K=10, predict_fn=None, test=None, topk=None):
    """users: array of evaluated users (those with >=1 relevant test item)."""
    if topk is None:
        topk = topk_lists(score_fn, users, seen, n_items, K)
    disc = 1.0 / np.log2(np.arange(2, K + 2))
    rec, ndcg = np.zeros(len(users)), np.zeros(len(users))
    for j, u in enumerate(users):
        rel = relevant[u]
        hits = np.isin(topk[j], rel)
        rec[j] = hits.sum() / len(rel)
        ndcg[j] = (hits * disc).sum() / disc[: min(len(rel), K)].sum()
    g = user_groups[users]
    res = {"Recall@K": rec.mean(), "NDCG@K": ndcg.mean(),
           "NDCG_active": ndcg[g == 1].mean(), "NDCG_inactive": ndcg[g == 0].mean()}
    res["UGap"] = abs(res["NDCG_active"] - res["NDCG_inactive"])
    flat = topk.ravel()
    pop_share = item_groups[flat].mean()
    res["PopShare"] = pop_share
    res["ExpGap"] = abs(pop_share - (1 - pop_share))
    cnt = np.bincount(flat, minlength=n_items).astype(float)
    srt = np.sort(cnt)
    n = len(srt)
    res["Gini@K"] = float((2 * np.arange(1, n + 1) - n - 1).dot(srt) / (n * srt.sum()))
    res["Cov@K"] = float((cnt > 0).mean())
    if predict_fn is not None and test is not None:
        p = predict_fn(test["user"].values, test["item"].values)
        tg = user_groups[test["user"].values]
        res["SP"] = float(abs(p[tg == 1].mean() - p[tg == 0].mean()))
    return res, topk
