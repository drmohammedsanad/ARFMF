import json, sys, numpy as np
from scipy.stats import ttest_rel
f = sys.argv[1]; R = json.load(open(f)); seeds = sorted(R)
names = list(dict.fromkeys(n for s in seeds for n in R[s]))
keys = ["RMSE", "NDCG@K", "Recall@K", "SP", "CalGap", "ValUnf", "ICalGap", "UGap", "ExpGap", "CExpGap", "Gini@K", "Cov@K"]
for n in names:
    ss = [s for s in seeds if n in R[s]]
    out = []
    for k in keys:
        v = [R[s][n][k] for s in ss if k in R[s][n]]
        if not v: continue
        sig = ""
        if n != "MF" and all(k in R[s].get("MF", {}) for s in ss) and len(v) > 2:
            p = ttest_rel(v, [R[s]["MF"][k] for s in ss]).pvalue; sig = "*" if p < 0.05 else ""
        out.append(f"{k}={np.mean(v):.4f}±{np.std(v):.3f}{sig}")
    extra = ""
    if n == "ARFMF": extra = " | alpha=" + ",".join(f"{R[s][n]['info']['alpha']:.3g}" for s in ss) + " beta=" + ",".join(f"{R[s][n]['info']['beta']:.3g}" for s in ss)
    print(f"{n:12s} ({len(ss)}) " + " ".join(out) + extra)
