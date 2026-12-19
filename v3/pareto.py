"""Accuracy-fairness trade-off curves (seed-0 split, test set): NDCG@10 vs amount-only exposure gap (CExpGap)
and user-side disparity, for AR-FMF over the budget rho, the non-adaptive variant over beta, and re-rankers over
their trade-off parameter. Usage: pareto.py DATASET SETTING"""
import sys, os, json; sys.argv += [] 
ds, setting = sys.argv[1], sys.argv[2]
sys.argv = [sys.argv[0], "--dataset", ds, "--setting", setting, "--models", "MF", "--seeds", "0", "--threads", "1"]
exec(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "run3.py")).read().split("# ---------------------------------------------------------------- test runs")[0])
S = Split(0); out = []
def rec(method, knob, r, extra=None):
    d = {"method": method, "knob": knob, **{k: r[k] for k in ["NDCG@K", "Recall@K", "UGap", "ExpGap", "CExpGap", "Gini@K", "Cov@K"] + (["RMSE", "CalGap", "SP"] if "RMSE" in r else [])}}
    if extra: d.update(extra)
    out.append(d); print(method, knob, "NDCG %.4f CExp %.4f UGap %.4f" % (r["NDCG@K"], r["CExpGap"], r["UGap"]), flush=True)
    json.dump(out, open(f"{A.out}/{ds}_{setting}_pareto{SUF}.json", "w"), indent=1, default=float)
ONLY = os.environ.get("ONLY_AR") == "1"
SUF = "_af" if ONLY else ""
base = mf_base(P, 0).fit(S.tr); rec("MF", None, evaluate(S, base, "test"))
for rho in [0.9, 0.8, 0.7, 0.6, 0.5, 0.4, 0.3]:
    m, _ = fit_arfmf(S, P, 0, rho); rec("AR-FMF", rho, evaluate(S, m, "test"), {"alpha": m.alpha, "beta": m.beta})
if ONLY: print("done"); sys.exit(0)
for b in AGRID[1:]:
    rec("AR-FMF (fixed beta)", b, evaluate(S, fixed_arfmf(P, 0, 0, b).fit(S.tr), "test"))
for x in [0.1, 0.3, 0.5, 0.7, 0.9]:
    m = rerank_model(base, S, "xQuAD", {"xlam": x}, "test"); rec("xQuAD", x, evaluate(S, m, "test", topk=m._topk, rating=False)); m._topk = None
for q in [0.1, 0.25, 0.5, 1.0, 2.0]:
    m = rerank_model(base, S, "CPFair", {"lc": 0.5, "lp": q}, "test"); rec("CPFair", q, evaluate(S, m, "test", topk=m._topk, rating=False)); m._topk = None
if not implicit:
    for w in [0.1, 1, 10, 100]:
        rec("FOCF", w, evaluate(S, FOCF(nU, nI, S.ug, init=base, lam=P["lam"], w=w).fit(S.tr), "test"))
print("done")
