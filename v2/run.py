"""AR-FMF v2 experiment runner.

  python run.py --dataset ml100k --data ../data/ml-100k/u.data
  python run.py --dataset ml1m   --data ../data/ml-1m/ratings.dat
  python run.py --dataset lastfm --data ../data/lastfm-360K/usersha1-artmbid-artname-plays.tsv

Protocol
  1. Per-user 70/10/20 train/validation/test split (seed s), groups from training data.
  2. Hyper-parameters tuned once on the seed-0 validation set:
       MF: lambda (max validation NDCG@10)
       FairMF: gamma; AR-FMF: (alpha, beta) grid; xQuAD: trade-off lambda
       Selection rule for fairness models: among settings with validation NDCG@10 >= 95% of MF
       (and, for explicit data, validation RMSE <= 102% of MF),
       choose the one minimising SP/SP_MF + ExpGap/ExpGap_MF.
  3. Five seeds (different splits and initialisations) evaluated on the test set.
"""
import argparse, json, os, time
import numpy as np
import pandas as pd

import torch
torch.set_num_threads(max(1, (os.cpu_count() or 2) // 2))
import data as D
from mf import ARFMF
from metrics import rmse_mae, ranking_and_fairness, topk_lists
from baselines import NeuMFWrapper, LightGCNWrapper, xquad_rerank

LAM_GRID = [5.0, 10.0, 25.0, 50.0]
FAIR_GRID = [0.0, 10.0, 50.0, 100.0, 500.0, 1000.0, 5000.0]   # AR-FMF (parity) alpha/beta grid
CENT_GRID = [0.0, 0.1, 1.0, 10.0, 100.0]          # centroid regulariser grid (FairMF, round-1 AR-FMF)
XQ_GRID = [0.1, 0.3, 0.5, 0.7, 0.9]


def build_eval(train, target, extra_seen, implicit, n_users, thr=4.0):
    seen_df = pd.concat([train, extra_seen]) if extra_seen is not None else train
    seen = [np.array([], dtype=int)] * n_users
    for u, g in seen_df.groupby("user")["item"]:
        seen[u] = g.values
    rel_df = target if implicit else target[target["rating"] >= thr]
    relevant = {u: g.values for u, g in rel_df.groupby("user")["item"]}
    users = np.array(sorted(relevant))
    return seen, relevant, users


def evaluate(model, ev, ug, ig, n_items, target, implicit, topk=None):
    seen, relevant, users = ev
    res, tk = ranking_and_fairness(model.score_users, users, seen, relevant, ug, ig, n_items,
                                   predict_fn=None if implicit else model.predict,
                                   test=None if implicit else target, topk=topk)
    if implicit and hasattr(model, "mu"):
        # prediction parity on preference scores for the MF family
        p = model.predict(target["user"].values, target["item"].values)
        tg = ug[target["user"].values]
        res["SP"] = float(abs(p[tg == 1].mean() - p[tg == 0].mean()))
    if not implicit and hasattr(model, "predict"):
        res["RMSE"], res["MAE"] = rmse_mae(model, target)
    return res


def fair_score(r, ref):
    return r["SP"] / max(ref["SP"], 1e-9) + r["ExpGap"] / max(ref["ExpGap"], 1e-9)


def select(cands, ref, rmse_cap=1.02):
    """Feasible: validation NDCG@10 >= 95% of MF and (explicit data) validation RMSE <= 102% of MF."""
    ok = [c for c in cands if c["res"]["NDCG@K"] >= 0.95 * ref["NDCG@K"]
          and ("RMSE" not in ref or c["res"]["RMSE"] <= rmse_cap * ref["RMSE"])]
    pool = ok if ok else cands
    return min(pool, key=lambda c: fair_score(c["res"], ref))


def profile_pop_share(train, ig, n_users):
    s = np.zeros(n_users)
    g = train.assign(p=ig[train["item"].values]).groupby("user")["p"].mean()
    s[g.index.values] = g.values
    return s


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True, choices=["ml100k", "ml1m", "lastfm"])
    ap.add_argument("--data", required=True)
    ap.add_argument("--seeds", type=int, default=5)
    ap.add_argument("--out", default="results")
    ap.add_argument("--k", type=int, default=20)
    ap.add_argument("--iters", type=int, default=15)
    ap.add_argument("--skip_neural", action="store_true")
    ap.add_argument("--implicit", action="store_true",
                    help="train the MF family with the confidence-weighted implicit loss also on MovieLens "
                         "(ranking mode); relevance stays rating >= 4, RMSE/MAE are not reported")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    implicit = args.dataset == "lastfm" or args.implicit
    rel_all = args.dataset == "lastfm"   # relevance: all test items (Last.fm) or rating >= 4 (MovieLens)
    loader = {"ml100k": D.load_ml100k, "ml1m": D.load_ml1m, "lastfm": D.load_lastfm}[args.dataset]
    df = D.reindex(loader(args.data))
    nU, nI = df["user"].nunique(), df["item"].nunique()
    stats = D.dataset_stats(df, args.dataset, implicit)
    print(stats, flush=True)
    conf_a = 1.0 if (implicit and not rel_all) else 10.0   # rating-based confidence on MovieLens, play counts on Last.fm
    mk = lambda ug, ig, **kw: ARFMF(nU, nI, ug, ig, k=args.k, iters=args.iters, implicit=implicit, conf_a=conf_a, **kw)

    # ---------------- tuning on seed-0 validation ----------------
    t0 = time.time()
    tr, va, te = D.split_per_user(df, seed=0)
    ug, ig = D.make_groups(tr, nU, nI)
    stats.update({"active_users": int(ug.sum()), "inactive_users": int(nU - ug.sum()),
                  "popular_items": int(ig.sum()), "longtail_items": int(nI - ig.sum()),
                  "train": len(tr), "val": len(va), "test": len(te)})
    ev = build_eval(tr, va, None, rel_all, nU)
    tuning = {"MF": [], "FairMF": [], "AR-FMF": [], "AR-FMF-centroid": [], "xQuAD": []}
    for lam in LAM_GRID:
        r = evaluate(mk(ug, ig, lam=lam).fit(tr), ev, ug, ig, nI, va, implicit)
        tuning["MF"].append({"lam": lam, "res": r}); print("MF", lam, r["NDCG@K"], flush=True)
    best_mf = max(tuning["MF"], key=lambda c: c["res"]["NDCG@K"])
    lam, ref = best_mf["lam"], best_mf["res"]
    for g in CENT_GRID[1:]:
        r = evaluate(mk(ug, ig, lam=lam, alpha=g, mode="centroid").fit(tr), ev, ug, ig, nI, va, implicit)
        tuning["FairMF"].append({"gamma": g, "res": r})
    for a in CENT_GRID:
        for b in CENT_GRID:
            r = evaluate(mk(ug, ig, lam=lam, alpha=a, beta=b, mode="centroid").fit(tr), ev, ug, ig, nI, va, implicit)
            tuning["AR-FMF-centroid"].append({"alpha": a, "beta": b, "res": r})
    for a in FAIR_GRID:
        for b in FAIR_GRID:
            r = evaluate(mk(ug, ig, lam=lam, alpha=a, beta=b).fit(tr), ev, ug, ig, nI, va, implicit)
            tuning["AR-FMF"].append({"alpha": a, "beta": b, "res": r})
            print("ARFMF", a, b, round(r["NDCG@K"], 4), round(r["SP"], 4), round(r["ExpGap"], 4), flush=True)
    best_fair = select(tuning["FairMF"], ref)
    best_ar = select(tuning["AR-FMF"], ref)
    best_arc = select(tuning["AR-FMF-centroid"], ref)
    base = mk(ug, ig, lam=lam).fit(tr)
    pps = profile_pop_share(tr, ig, nU)
    for xl in XQ_GRID:
        tk = xquad_rerank(base.score_users, ev[2], ev[0], ig, pps, lam=xl)
        r = evaluate(base, ev, ug, ig, nI, va, implicit, topk=tk)
        tuning["xQuAD"].append({"xlam": xl, "res": r})
    best_xq = select(tuning["xQuAD"], ref)
    chosen = {"MF": {"lam": lam}, "FairMF": {"lam": lam, "gamma": best_fair["gamma"]},
              "AR-FMF": {"lam": lam, "alpha": best_ar["alpha"], "beta": best_ar["beta"]},
              "AR-FMF-centroid": {"lam": lam, "alpha": best_arc["alpha"], "beta": best_arc["beta"]},
              "xQuAD": {"lam": lam, "xlam": best_xq["xlam"]}}
    print("chosen", chosen, "tuning time", time.time() - t0, flush=True)
    json.dump({"stats": stats, "chosen": chosen, "tuning": tuning},
              open(f"{args.out}/{args.dataset}_tuning.json", "w"), indent=1, default=float)

    # ---------------- test runs over seeds ----------------
    runs = []
    for s in range(args.seeds):
        tr, va, te = D.split_per_user(df, seed=s)
        ug, ig = D.make_groups(tr, nU, nI)
        ev = build_eval(tr, te, va, rel_all, nU)
        trv = pd.concat([tr, va])  # final models trained on train+validation
        row = {}
        mf = mk(ug, ig, lam=lam, seed=s).fit(trv)
        row["MF"] = evaluate(mf, ev, ug, ig, nI, te, implicit)
        row["FairMF"] = evaluate(mk(ug, ig, lam=lam, alpha=chosen["FairMF"]["gamma"], mode="centroid", seed=s).fit(trv), ev, ug, ig, nI, te, implicit)
        c = chosen["AR-FMF-centroid"]
        row["AR-FMF-centroid"] = evaluate(mk(ug, ig, lam=lam, alpha=c["alpha"], beta=c["beta"], mode="centroid", seed=s).fit(trv), ev, ug, ig, nI, te, implicit)
        ar = mk(ug, ig, lam=lam, alpha=chosen["AR-FMF"]["alpha"], beta=chosen["AR-FMF"]["beta"], seed=s).fit(trv)
        row["AR-FMF"] = evaluate(ar, ev, ug, ig, nI, te, implicit)
        row["AR-FMF"]["objective_history"] = ar.history
        pps = profile_pop_share(trv, ig, nU)
        tk = xquad_rerank(mf.score_users, ev[2], ev[0], ig, pps, lam=chosen["xQuAD"]["xlam"])
        row["MF+xQuAD"] = evaluate(mf, ev, ug, ig, nI, te, implicit, topk=tk)
        row["MF+xQuAD"].pop("RMSE", None); row["MF+xQuAD"].pop("MAE", None); row["MF+xQuAD"].pop("SP", None)
        if not args.skip_neural:
            t1 = time.time()
            row["NeuMF"] = evaluate(NeuMFWrapper(nU, nI, implicit, seed=s).fit(trv), ev, ug, ig, nI, te, implicit)
            lg = LightGCNWrapper(nU, nI, seed=s).fit(trv)
            r = evaluate(lg, ev, ug, ig, nI, te, True)   # ranking-only model: no RMSE/SP
            r.pop("SP", None)
            row["LightGCN"] = r
            print("neural time", time.time() - t1, flush=True)
        runs.append(row)
        print("seed", s, {m: round(v["NDCG@K"], 4) for m, v in row.items()}, flush=True)
        json.dump({"stats": stats, "chosen": chosen, "runs": runs},
                  open(f"{args.out}/{args.dataset}_runs.json", "w"), indent=1, default=float)
    print("done", flush=True)


if __name__ == "__main__":
    main()
