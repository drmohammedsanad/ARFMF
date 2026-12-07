"""Re-run of the neural baselines trained for top-K ranking.
NeuMF: implicit training (all interactions positive, 4 sampled negatives, BCE), lr 1e-3, batch 4096, 20 epochs.
LightGCN: BPR, 3 layers, d=64, lr 1e-2, batch 8192, 50 epochs.
Learning rates selected on the ML-100K seed-0 validation set from {1e-3, 5e-3, 1e-2}
(LightGCN: 0.123 / 0.156 / 0.168 NDCG@10; NeuMF: 1e-3 best with 0.167 vs 0.109 at 5e-3).
  python neural_rank.py --dataset ml1m --data ..\\data\\ml-1m\\ratings.dat
Writes results/<dataset>_neural_rank.json with per-seed 'NeuMF' and 'LightGCN' rows."""
import argparse, json, os, time
import numpy as np, pandas as pd, torch
torch.set_num_threads(max(1, (os.cpu_count() or 2) // 2))
import data as D
from run import build_eval, evaluate
from baselines import NeuMFWrapper, LightGCNWrapper

ap = argparse.ArgumentParser(); ap.add_argument("--dataset", required=True); ap.add_argument("--data", required=True)
ap.add_argument("--out", default="results"); ap.add_argument("--seeds", type=int, default=5)
a = ap.parse_args()
implicit = a.dataset == "lastfm"
loader = {"ml100k": D.load_ml100k, "ml1m": D.load_ml1m, "lastfm": D.load_lastfm}[a.dataset]
df = D.reindex(loader(a.data)); nU, nI = df["user"].nunique(), df["item"].nunique()
runs = []
for s in range(a.seeds):
    t0 = time.time()
    tr, va, te = D.split_per_user(df, seed=s)
    ug, ig = D.make_groups(tr, nU, nI)
    ev = build_eval(tr, te, va, implicit, nU)
    trv = pd.concat([tr, va])
    row = {}
    for name, model in [("NeuMF", NeuMFWrapper(nU, nI, True, lr=1e-3, epochs=20, batch=4096, seed=s)),
                        ("LightGCN", LightGCNWrapper(nU, nI, lr=1e-2, epochs=50, batch=8192, seed=s))]:
        r = evaluate(model.fit(trv), ev, ug, ig, nI, te, True)
        r.pop("SP", None); row[name] = r
    runs.append(row)
    print("seed", s, {k: round(v["NDCG@K"], 4) for k, v in row.items()}, "time", round(time.time() - t0), flush=True)
    json.dump({"runs": runs}, open(f"{a.out}/{a.dataset}_neural_rank.json", "w"), indent=1, default=float)
for m in ["NeuMF", "LightGCN"]:
    print(m, " ".join(f"{k}={np.mean([r[m][k] for r in runs]):.4f}+-{np.std([r[m][k] for r in runs]):.4f}"
                      for k in ["Recall@K", "NDCG@K", "UGap", "ExpGap", "Gini@K", "Cov@K"]))
