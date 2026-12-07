"""Adds the AR-FMF+xQuAD row: AR-FMF (chosen alpha, beta) re-ranked with xQuAD (chosen trade-off),
for every seed, using the hyper-parameters stored in results/<dataset>_tuning.json.
  python add_hybrid.py --dataset ml100k --data ..\\data\\ml-100k\\u.data
Writes results/<dataset>_hybrid.json and prints mean +- std."""
import argparse, json
import numpy as np, pandas as pd
import data as D
from mf import ARFMF
from run import build_eval, evaluate, profile_pop_share
from baselines import xquad_rerank

ap = argparse.ArgumentParser()
ap.add_argument("--dataset", required=True); ap.add_argument("--data", required=True)
ap.add_argument("--out", default="results"); ap.add_argument("--seeds", type=int, default=5)
ap.add_argument("--implicit", action="store_true")
a = ap.parse_args()
rel_all = a.dataset == "lastfm"
implicit = rel_all or a.implicit
conf_a = 1.0 if (implicit and not rel_all) else 10.0
loader = {"ml100k": D.load_ml100k, "ml1m": D.load_ml1m, "lastfm": D.load_lastfm}[a.dataset]
df = D.reindex(loader(a.data)); nU, nI = df["user"].nunique(), df["item"].nunique()
ch = json.load(open(f"{a.out}/{a.dataset}_tuning.json"))["chosen"]
c, xl = ch["AR-FMF"], ch["xQuAD"]["xlam"]
runs = []
for s in range(a.seeds):
    tr, va, te = D.split_per_user(df, seed=s)
    ug, ig = D.make_groups(tr, nU, nI)
    ev = build_eval(tr, te, va, rel_all, nU)
    trv = pd.concat([tr, va])
    m = ARFMF(nU, nI, ug, ig, lam=c["lam"], alpha=c["alpha"], beta=c["beta"], implicit=implicit, conf_a=conf_a, seed=s).fit(trv)
    tk = xquad_rerank(m.score_users, ev[2], ev[0], ig, profile_pop_share(trv, ig, nU), lam=xl)
    r = evaluate(m, ev, ug, ig, nI, te, implicit, topk=tk)
    for k in ("RMSE", "MAE"):
        r.pop(k, None)
    runs.append(r); print("seed", s, round(r["NDCG@K"], 4), round(r["ExpGap"], 4), flush=True)
json.dump({"chosen": {"AR-FMF": c, "xlam": xl}, "runs": runs}, open(f"{a.out}/{a.dataset}_hybrid.json", "w"), indent=1, default=float)
for k in ["Recall@K", "NDCG@K", "SP", "UGap", "ExpGap", "Gini@K", "Cov@K"]:
    v = [r[k] for r in runs]; print(f"{k}: {np.mean(v):.4f} +- {np.std(v):.4f}")
