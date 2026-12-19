"""Validation tuning of ranking baselines (seed-0 split). Usage: tune_base.py DATASET MODEL [--quick]"""
import sys, time, json, itertools, os; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import *
from baselines3 import *
from mf3 import ARFMF3
from run import build_eval
from metrics import ranking_and_fairness
torch.set_num_threads(int(os.environ.get("NT", 4)))
ds, model = sys.argv[1], sys.argv[2]
df = load(ds); nU, nI = df.user.nunique(), df.item.nunique()
implicit_rel = ds == 'lastfm'
tr, va, te = D.split_per_user(df, seed=0)
ug, ig = D.make_groups(tr, nU, nI)
ev = build_eval(tr, va, None, implicit_rel, nU)
def full(m): return ranking_and_fairness(m.score_users, ev[2], ev[0], ev[1], ug, ig, nI)[0]
vf = lambda m: full(m)["NDCG@K"]
G = {
 "EASE": dict(lam=[50, 100, 250, 500, 1000, 2000, 5000]),
 "LightGCN": dict(lr=[1e-3, 5e-3, 1e-2], reg=[1e-5, 1e-4, 1e-3], layers=[1, 2, 3]),
 "SimGCL": dict(lr=[5e-3], cl=[0.05, 0.2], eps=[0.1, 0.2], layers=[2]),
 "NeuMF": dict(lr=[1e-3, 5e-3], k=[16, 32, 64], neg=[4, 8]),
 "BPR": dict(lr=[1e-3, 5e-3, 1e-2], reg=[1e-5, 1e-4, 1e-3]),
 "PDA": dict(gamma=[0.02, 0.05, 0.1, 0.15, 0.2, 0.25]),
 "iALS": dict(lam=[1, 5, 10, 25, 50, 100], k=[20, 64], conf_a=[1, 5, 10]),
}[model]
if ds != 'ml100k':   # reduced grids on the larger datasets, centred on the ML-100K optimum
    G = {**G, **{"LightGCN": dict(lr=[1e-3, 5e-3], reg=[1e-4], layers=[1, 2, 3]),
                 "SimGCL": dict(lr=[1e-3], cl=[0.05], eps=[0.1], layers=[2]),
                 "NeuMF": dict(lr=[1e-3], k=[32, 64], neg=[4, 8]),
                 "BPR": dict(lr=[1e-3, 5e-3], reg=[1e-4, 1e-3])}.get(model, {})}
BATCH = int(os.environ.get("BATCH", 2048 if ds == 'ml100k' else 8192))
out_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'tuning') + f'/{ds}_{model}.json'; os.makedirs(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'tuning'), exist_ok=True)
res = []
base_bpr = None
if model == "PDA":
    bp = json.load(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'tuning') + f'/{ds}_BPR.json'))["best"]["params"]
if os.path.exists(out_path):
    res = json.load(open(out_path))['grid']
for vals in itertools.product(*G.values()):
    p = dict(zip(G.keys(), vals)); t = time.time()
    if any(c['params'] == p for c in res): continue
    if model == "EASE": m = EASE(nU, nI, **p).fit(tr)
    elif model == "LightGCN": m = LightGCN(nU, nI, max_epochs=200, batch=BATCH, **p).fit(tr, val_fn=vf, patience=5)
    elif model == "SimGCL": m = LightGCN(nU, nI, max_epochs=100, reg=1e-4, batch=BATCH, **p).fit(tr, val_fn=vf, patience=5)
    elif model == "NeuMF": m = NeuMF(nU, nI, max_epochs=100, **p).fit(tr, val_fn=vf, patience=5)
    elif model == "BPR": m = PDA(nU, nI, gamma=0.0, max_epochs=200, batch=BATCH, **p).fit(tr, val_fn=vf, patience=5)
    elif model == "PDA": m = PDA(nU, nI, max_epochs=200, lr=bp["lr"], reg=bp["reg"], batch=BATCH, **p).fit(tr, val_fn=vf, patience=5)
    elif model == "iALS":
        conf = p.pop("conf_a"); m = ARFMF3(nU, nI, implicit=True, conf_a=conf, **p).fit(tr); p["conf_a"] = conf
    r = full(m); r = {k: float(v) for k, v in r.items()}
    res.append({"params": p, "epoch": getattr(m, "best_epoch", None), "res": r, "time": time.time() - t})
    print(model, p, "NDCG", round(r["NDCG@K"], 4), "ep", getattr(m, "best_epoch", None), "t", round(time.time() - t), flush=True)
    best = max(res, key=lambda c: c["res"]["NDCG@K"])
    json.dump({"grid": res, "best": best, "batch": BATCH}, open(out_path, "w"), indent=1)
best = max(res, key=lambda c: c["res"]["NDCG@K"])
print("BEST", best["params"], best["epoch"], round(best["res"]["NDCG@K"], 4))
