"""LaTeX tables for round 3 from out/<ds>_<setting>_runs.json (+ PC runs merged)."""
import json, os, sys, numpy as np
from scipy.stats import ttest_rel
OUT = sys.argv[1] if len(sys.argv) > 1 else "out"; TAB = sys.argv[2] if len(sys.argv) > 2 else "tables"
os.makedirs(TAB, exist_ok=True)
NAMES = {"MF": "MF", "FOCF": "FOCF", "ARFMF-R2": "AR-FMF (R2)", "ARFMF-grid": "AR-FMF (grid)", "ARFMF": "\\textbf{AR-FMF}",
         "xQuAD": "MF+xQuAD", "CPFair": "MF+CPFair", "ARFMF+xQuAD": "\\textbf{AR-FMF}+xQuAD", "EASE": "EASE", "BPR": "BPR-MF",
         "PDA": "PDA", "NeuMF": "NeuMF", "LightGCN": "LightGCN", "SimGCL": "SimGCL"}
DSN = {"ml100k": "MovieLens-100K", "ml1m": "MovieLens-1M", "lastfm": "Last.fm-360K"}
def load(ds, st):
    R = {}
    for f in [f"{OUT}/{ds}_{st}_runs.json", f"{OUT}/{ds}_{st}_runs_nn.json", f"{OUT}/{ds}_{st}_runs_nnc.json", f"{OUT}/pc/{ds}_{st}_runs.json", f"{OUT}/{ds}_{st}_runs_af.json"]:
        if os.path.exists(f):
            for s, row in json.load(open(f)).items(): R.setdefault(s, {}).update(row)
    return R
def cell(R, n, k, best, low):
    ss = sorted(s for s in R if n in R[s] and k in R[s][n])
    if not ss: return "--"
    v = np.array([R[s][n][k] for s in ss]); m = v.mean()
    sig = ""
    if n != "MF" and all("MF" in R[s] and k in R[s]["MF"] for s in ss) and len(ss) > 2:
        if ttest_rel(v, [R[s]["MF"][k] for s in ss]).pvalue < 0.05: sig = "$^{*}$"
    t = f"{m:.4f}$\\pm${v.std():.3f}"
    if best is not None and abs(round(m, 4) - round(best, 4)) < 1e-12: t = "\\textbf{" + t + "}"
    return t + sig
def table(st, dss, order, cols, caption, label):
    head = " & ".join(c[1] for c in cols)
    L = [f"\\begin{{table*}}[t]\\centering\\caption{{{caption}}}\\label{{{label}}}",
         f"\\resizebox{{\\linewidth}}{{!}}{{\\begin{{tabular}}{{l{'c' * len(cols)}}}\\toprule", f"Model & {head}\\\\"]
    for ds in dss:
        R = load(ds, st)
        if not R: continue
        L.append(f"\\midrule\\multicolumn{{{len(cols) + 1}}}{{c}}{{\\textbf{{{DSN[ds]}}}}}\\\\\\midrule")
        names = [n for n in order if any(n in R[s] for s in R)]
        bests = {}
        for k, _, low in cols:
            ms = [np.mean([R[s][n][k] for s in R if n in R[s] and k in R[s][n]]) for n in names if any(n in R[s] and k in R[s][n] for s in R)]
            bests[k] = (min(ms) if low else max(ms)) if ms else None
        for n in names:
            L.append(NAMES[n] + " & " + " & ".join(cell(R, n, k, bests[k], low) for k, _, low in cols) + " \\\\")
    L.append("\\bottomrule\\end{tabular}}\\end{table*}")
    return "\n".join(L)
rating_cols = [("RMSE", "RMSE$\\downarrow$", True), ("NDCG@K", "NDCG@10$\\uparrow$", False), ("SP", "SP", None),
               ("CalGap", "CalGap$\\downarrow$", True), ("ValUnf", "ValUnf$\\downarrow$", True), ("UGap", "UGap$\\downarrow$", True),
               ("ExpGap", "ExpGap$\\downarrow$", True), ("CExpGap", "CExpGap$\\downarrow$", True), ("Cov@K", "Cov@10$\\uparrow$", False)]
rank_cols = [("Recall@K", "Recall@10$\\uparrow$", False), ("NDCG@K", "NDCG@10$\\uparrow$", False), ("UGap", "UGap$\\downarrow$", True),
             ("ExpGap", "ExpGap$\\downarrow$", True), ("CExpGap", "CExpGap$\\downarrow$", True), ("Gini@K", "Gini@10$\\downarrow$", True), ("Cov@K", "Cov@10$\\uparrow$", False)]
# SP: no best marking (not a target)
def fix_sp(cols): return [(k, h, l) for k, h, l in cols]
open(f"{TAB}/results_rating.tex", "w").write(table("rating", ["ml100k", "ml1m"],
    ["MF", "FOCF", "ARFMF-R2", "ARFMF-grid", "ARFMF", "xQuAD", "CPFair", "ARFMF+xQuAD"],
    [(k, h, (l if l is not None else True)) if k != "SP" else (k, h, True) for k, h, l in rating_cols],
    "Rating-prediction setting (MovieLens). Mean$\\pm$std over five seeds; best value per dataset in bold; $^{*}$: differs from MF with $p<0.05$ (paired $t$-test). SP mixes amount and value and is not a target of AR-FMF; CalGap, ValUnf and CExpGap measure amount-driven disparity. Re-rankers do not change predicted ratings, so RMSE, SP, CalGap and ValUnf are not shown for them.",
    "tab:results_rating"))
open(f"{TAB}/results_ranking.tex", "w").write(table("ranking", ["ml100k", "ml1m", "lastfm"],
    ["MF", "ARFMF-R2", "ARFMF-grid", "ARFMF", "EASE", "BPR", "PDA", "NeuMF", "LightGCN", "SimGCL", "xQuAD", "CPFair", "ARFMF+xQuAD"],
    rank_cols, "Top-$K$ ranking setting. Mean$\\pm$std over five seeds, $K=10$, full ranking; best value per dataset in bold; $^{*}$: differs from MF (implicit ALS) with $p<0.05$ (paired $t$-test).",
    "tab:results_ranking"))
print("ok")
