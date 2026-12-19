"""AR-FMF round-3 experiment runner.
  python run3.py --dataset ml100k --setting rating  --models MF,ARFMF,ARFMF-grid,ARFMF-R2,FOCF,xQuAD,CPFair,ARFMF+xQuAD
  python run3.py --dataset lastfm --setting ranking --models MF,ARFMF,ARFMF-grid,ARFMF-R2,xQuAD,CPFair,ARFMF+xQuAD,EASE,BPR,PDA,NeuMF,LightGCN,SimGCL
Protocol: per-user 70/10/20 split per seed; groups and value strata from the training split; all models trained
on the training split; validation used for tuning (seed 0), early stopping, and the adaptive weights; test reported.
"""
import argparse, json, os, sys, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import *
from mf3 import ARFMF3
from adaptive import user_cal_gap, item_cexp, user_ugap
from baselines3 import EASE, LightGCN, NeuMF, PDA, FOCF, cpfair_rerank
from run import build_eval, profile_pop_share
from metrics import ranking_and_fairness, rmse_mae
from baselines import xquad_rerank
import torch


ap = argparse.ArgumentParser()
ap.add_argument("--dataset", required=True); ap.add_argument("--setting", required=True, choices=["rating", "ranking"])
ap.add_argument("--models", required=True); ap.add_argument("--seeds", type=int, default=5)
ap.add_argument("--rho", type=float, default=0.6); ap.add_argument("--out", default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "out"))
ap.add_argument("--iters", type=int, default=30); ap.add_argument("--threads", type=int, default=2)
ap.add_argument("--tag", default=""); ap.add_argument("--delta", type=float, default=0.10)
A = ap.parse_args(); torch.set_num_threads(A.threads)
DELTA = A.delta if A.delta >= 0 else None
os.makedirs(A.out, exist_ok=True)
models = A.models.split(","); ds, setting = A.dataset, A.setting
implicit = setting == "ranking"; lf = ds == "lastfm"
df = load(ds); nU, nI = df.user.nunique(), df.item.nunique()
TUNE = f"{A.out}/{ds}_{setting}_tuning.json"
tuning = json.load(open(TUNE)) if os.path.exists(TUNE) else {}
def save_tuning(): json.dump(tuning, open(TUNE, "w"), indent=1, default=float)

class Split:
    def __init__(self, seed):
        self.tr, self.va, self.te = D.split_per_user(df, seed=seed)
        self.ug, self.ig = D.make_groups(self.tr, nU, nI)
        self.us, _ = value_strata(self.tr, nU, "user", implicit=lf)
        self.is_, _ = value_strata(self.tr, nI, "item", implicit=lf)
        self.evv = build_eval(self.tr, self.va, None, lf, nU)
        self.evt = build_eval(self.tr, self.te, self.va, lf, nU)
        self.pps = profile_pop_share(self.tr, self.ig, nU)

def evaluate(S, m, phase="val", topk=None, rating=True):
    ev, tgt = (S.evv, S.va) if phase == "val" else (S.evt, S.te)
    r, tk = ranking_and_fairness(m.score_users, ev[2], ev[0], ev[1], S.ug, S.ig, nI, topk=topk)
    r = {k: float(v) for k, v in r.items()}
    r["CExpGap"] = float(cond_exposure_gap(tk, S.ig, S.is_))
    if not implicit and rating and hasattr(m, "predict"):
        r["RMSE"], r["MAE"] = map(float, rmse_mae(m, tgt))
        r.update({k: float(v) for k, v in level_metrics(m, tgt, S.ug, S.ig, S.us, S.is_).items()})
        r.update(yao_huang(m, tgt, S.ug))
    return r

def user_disp(r): return r["CalGap"] if not implicit else r["UGap"]

def select(cands, ref, ndcg_floor=0.9, rmse_cap=1.02):
    """least amount-only disparity (user + item, normalised by the base model) among settings with
    validation NDCG@10 >= 90% of the base model and, for ratings, RMSE <= 102% of the base model."""
    ok = [c for c in cands if c["res"]["NDCG@K"] >= ndcg_floor * ref["NDCG@K"]
          and ("RMSE" not in ref or c["res"]["RMSE"] <= rmse_cap * ref["RMSE"])]
    pool = ok if ok else cands
    f = lambda r: user_disp(r) / max(user_disp(ref), 1e-9) + r["CExpGap"] / max(ref["CExpGap"], 1e-9)
    return min(pool, key=lambda c: f(c["res"]))

# ---------------------------------------------------------------- model factories
def mf_base(p, seed): 
    if implicit: return ARFMF3(nU, nI, implicit=True, k=p["k"], lam=p["lam"], conf_a=p["conf_a"], iters=A.iters, seed=seed)
    return ARFMF3(nU, nI, k=p["k"], lam=p["lam"], iters=A.iters, seed=seed)

def fit_arfmf(S, p, seed, rho, return_model=True):
    base = mf_base(p, seed).fit(S.tr)
    fi = item_cexp(S.evv[2], S.evv[0], S.ig, S.is_, nI, relevant=S.evv[1])
    if implicit:
        fu, seu = user_ugap(S.evv[2], S.evv[0], S.evv[1], S.ug, S.ig, nI)
    else:
        fu, seu = user_cal_gap(S.va, S.ug)
    Du, se, Di = fu(base), seu(base), fi(base); nd0 = fi.ndcg
    ad = dict(eps_u=max(rho * Du, 2 * se), fn_u=fu, eps_i=rho * Di, fn_i=fi, eta=0.5, w0=1.0, wmax=1e5, step=0.05, emax=1.0,
              acc_floor=(1 - DELTA) * nd0 if DELTA is not None else None)
    m = mf_base(p, seed); m.mode = "self"; m.fit(S.tr, adapt=ad)
    m.info = {"Du_base": Du, "Du_se": se, "Di_base": Di, "eps_u": ad["eps_u"], "eps_i": ad["eps_i"], "ndcg_base": nd0, "acc_floor": ad["acc_floor"],
              "alpha": m.alpha, "beta": m.beta, "trace": m.trace}
    return m, base

def fixed_arfmf(p, seed, a, b, mode="self"):
    m = mf_base(p, seed); m.mode = mode; m.alpha, m.beta = a, b; return m

# ---------------------------------------------------------------- tuning (seed 0)
S0 = Split(0)
if "MF" not in tuning:
    grid = ([dict(lam=l, k=k, conf_a=c) for l in [5, 10, 25, 50, 100] for k in [20, 64] for c in [1, 5, 10]] if implicit
            else [dict(lam=l, k=k) for l in [2, 5, 10, 25] for k in [20, 64]])
    res = []
    for p in grid:
        r = evaluate(S0, mf_base(p, 0).fit(S0.tr)); res.append({"params": p, "res": r}); print("MF", p, round(r["NDCG@K"], 4), r.get("RMSE"), flush=True)
    key = (lambda c: c["res"]["NDCG@K"]) if implicit else (lambda c: -c["res"]["RMSE"])
    tuning["MF"] = {"grid": res, "best": max(res, key=key)}; save_tuning()
P = tuning["MF"]["best"]["params"]; REF = tuning["MF"]["best"]["res"]
print("MF params", P, flush=True)

def tune(name, cands_fn):
    if name in tuning: return tuning[name]["best"]["params"]
    res = []
    for p, mk in cands_fn():
        t = time.time(); m = mk(); r = evaluate(S0, m, topk=getattr(m, "_topk", None))
        res.append({"params": p, "res": r}); print(name, p, "NDCG %.4f CExp %.4f udisp %.4f" % (r["NDCG@K"], r["CExpGap"], user_disp(r)) if "UGap" in r else "", round(time.time() - t), flush=True)
    tuning[name] = {"grid": res, "best": select(res, REF)}; save_tuning()
    return tuning[name]["best"]["params"]

AGRID = [0, .25, .5, .75, 1.0] if implicit else [0, 1, 3, 10, 30, 100, 300]
R2GRID = [0, 10, 100, 1000, 5000]
def rerank_model(base, S, kind, p, phase="val"):
    ev = S.evv if phase == "val" else S.evt
    if kind == "xQuAD": tk = xquad_rerank(base.score_users, ev[2], ev[0], S.ig, S.pps, lam=p["xlam"])
    else: tk = cpfair_rerank(base.score_users, ev[2], ev[0], S.ug, S.ig, lam_c=p["lc"], lam_p=p["lp"])
    base._topk = tk; return base

if "ARFMF-grid" in models:
    tune("ARFMF-grid", lambda: [({"alpha": a, "beta": b}, (lambda a=a, b=b: fixed_arfmf(P, 0, a, b).fit(S0.tr))) for a in AGRID for b in AGRID])
if "ARFMF-R2" in models:
    # R2 formulation: unbiased MF with global level-parity regularisers (explicit); for implicit, the same regulariser on iALS
    def r2fit(a, b):
        m = ARFMF3(nU, nI, k=P["k"], lam=P["lam"], iters=A.iters, seed=0, mode="global", bias=False, implicit=implicit,
                   conf_a=P.get("conf_a", 10.0), alpha=a, beta=b)
        if implicit: m._levelreg = True
        return m.fit(S0.tr)
    tune("ARFMF-R2", lambda: [({"alpha": a, "beta": b}, (lambda a=a, b=b: r2fit(a, b))) for a in R2GRID for b in R2GRID])
if not implicit and "FOCF" in models:
    _bf = mf_base(P, 0).fit(S0.tr)
    tune("FOCF", lambda: [({"w": w}, (lambda w=w: FOCF(nU, nI, S0.ug, init=_bf, lam=P["lam"], w=w).fit(S0.tr))) for w in [0.1, 1, 10, 100]])
if "xQuAD" in models or "ARFMF+xQuAD" in models:
    _b0 = mf_base(P, 0).fit(S0.tr)
    tune("xQuAD", lambda: [({"xlam": x}, (lambda x=x: rerank_model(_b0, S0, "xQuAD", {"xlam": x}))) for x in [0.1, 0.3, 0.5, 0.7, 0.9]])
if "CPFair" in models:
    _b0 = mf_base(P, 0).fit(S0.tr)
    tune("CPFair", lambda: [({"lc": c, "lp": q}, (lambda c=c, q=q: rerank_model(_b0, S0, "CPFair", {"lc": c, "lp": q}))) for c in [0.1, 0.5, 1.0] for q in [0.1, 0.5, 1.0]])

def tb(name):
    f0 = os.path.join(os.path.dirname(os.path.abspath(__file__)), "tuning") + f"/{ds}_{name}.json"
    f = f0
    if not os.path.exists(f): return None
    J = json.load(open(f)); J["best"]["batch"] = J.get("batch", 2048); return J["best"]

# ---------------------------------------------------------------- test runs
RUNS = f"{A.out}/{ds}_{setting}_runs{A.tag}.json"
runs = json.load(open(RUNS)) if os.path.exists(RUNS) else {}
def put(seed, name, r):
    runs.setdefault(str(seed), {})[name] = r; json.dump(runs, open(RUNS, "w"), indent=1, default=float)
for s in range(A.seeds):
    S = Split(s); done = runs.get(str(s), {})
    base = None
    def get_base():
        global base
        if base is None: base = mf_base(P, s).fit(S.tr)
        return base
    for name in models:
        if name in done: continue
        t = time.time()
        if name == "MF": r = evaluate(S, get_base(), "test")
        elif name == "ARFMF":
            m, _ = fit_arfmf(S, P, s, A.rho); r = evaluate(S, m, "test"); r["info"] = m.info
            S._arfmf = m
        elif name == "ARFMF-grid":
            q = tuning[name]["best"]["params"]; r = evaluate(S, fixed_arfmf(P, s, q["alpha"], q["beta"]).fit(S.tr), "test"); r["params"] = q
        elif name == "ARFMF-R2":
            q = tuning[name]["best"]["params"]
            m = ARFMF3(nU, nI, k=P["k"], lam=P["lam"], iters=A.iters, seed=s, mode="global", bias=False, implicit=implicit,
                       conf_a=P.get("conf_a", 10.0), alpha=q["alpha"], beta=q["beta"])
            m._levelreg = True; m.fit(S.tr)
            r = evaluate(S, m, "test"); r["params"] = q
        elif name == "FOCF":
            q = tuning[name]["best"]["params"]; r = evaluate(S, FOCF(nU, nI, S.ug, init=get_base(), lam=P["lam"], w=q["w"], seed=s).fit(S.tr), "test"); r["params"] = q
        elif name in ("xQuAD", "CPFair"):
            q = tuning[name]["best"]["params"]; m = rerank_model(get_base(), S, name, q, "test")
            r = evaluate(S, m, "test", topk=m._topk, rating=False); m._topk = None
        elif name == "ARFMF+xQuAD":
            if not hasattr(S, "_arfmf"): S._arfmf, _ = fit_arfmf(S, P, s, A.rho)
            q = tuning["xQuAD"]["best"]["params"]; m = rerank_model(S._arfmf, S, "xQuAD", q, "test")
            r = evaluate(S, m, "test", topk=m._topk, rating=False); m._topk = None
        else:   # ranking baselines tuned by tune_base.py
            b = tb(name); q = b["params"]
            vf = lambda mm: ranking_and_fairness(mm.score_users, S.evv[2], S.evv[0], S.evv[1], S.ug, S.ig, nI)[0]["NDCG@K"]
            B = b.get("batch", 2048)
            if name == "EASE": m = EASE(nU, nI, **q).fit(S.tr)
            elif name == "LightGCN": m = LightGCN(nU, nI, max_epochs=200, batch=B, seed=s, **q).fit(S.tr, val_fn=vf, patience=5)
            elif name == "SimGCL": m = LightGCN(nU, nI, max_epochs=100, reg=1e-4, batch=B, seed=s, **q).fit(S.tr, val_fn=vf, patience=5)
            elif name == "NeuMF": m = NeuMF(nU, nI, max_epochs=100, seed=s, **q).fit(S.tr, val_fn=vf, patience=5)
            elif name == "BPR": m = PDA(nU, nI, gamma=0.0, max_epochs=200, batch=B, seed=s, **q).fit(S.tr, val_fn=vf, patience=5)
            elif name == "PDA":
                bp = tb("BPR")["params"]; m = PDA(nU, nI, max_epochs=200, lr=bp["lr"], reg=bp["reg"], batch=B, seed=s, **q).fit(S.tr, val_fn=vf, patience=5)
            r = evaluate(S, m, "test", rating=False); r["params"] = q; r["epoch"] = getattr(m, "best_epoch", None)
        r["time"] = time.time() - t
        put(s, name, r)
        print(f"seed {s} {name:12s} NDCG={r['NDCG@K']:.4f} UGap={r['UGap']:.4f} CExp={r['CExpGap']:.4f} ExpGap={r['ExpGap']:.4f}"
              + (f" RMSE={r['RMSE']:.4f} CalGap={r['CalGap']:.4f}" if "RMSE" in r else "") + f" t={r['time']:.0f}", flush=True)
print("done")
