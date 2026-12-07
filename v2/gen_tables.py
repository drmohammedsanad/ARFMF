"""Generate Overleaf tables and the sensitivity figure.
  python gen_tables.py --res results --rank results_rank --out overleaf_gen
results/      : rating-mode runs (MovieLens), Last.fm runs, *_hybrid.json, *_neural_rank.json, *_tuning.json
results_rank/ : ranking-mode (implicit loss) runs on MovieLens (run.py --implicit) and their *_hybrid.json
"""
import argparse, json, os
import numpy as np
from scipy.stats import ttest_rel

ap = argparse.ArgumentParser(); ap.add_argument("--res", default="results"); ap.add_argument("--rank", default="results_rank")
ap.add_argument("--out", default="overleaf_gen")
a = ap.parse_args()
os.makedirs(f"{a.out}/tables", exist_ok=True); os.makedirs(f"{a.out}/figures", exist_ok=True)
NAMES = {"ml100k": "MovieLens-100K", "ml1m": "MovieLens-1M", "lastfm": "Last.fm-360K"}
LABEL = {"AR-FMF-centroid": "AR-FMF (centroid)", "AR-FMF": "\\textbf{AR-FMF}", "AR-FMF+xQuAD": "\\textbf{AR-FMF+xQuAD}"}
load = lambda p: json.load(open(p)) if os.path.exists(p) else None


def collect(resdir, d, with_neural):
    r = load(f"{resdir}/{d}_runs.json")
    if r is None:
        return None
    runs = r["runs"]
    for i in range(len(runs)):
        runs[i].pop("NeuMF", None); runs[i].pop("LightGCN", None)   # first-run neural rows are superseded
    h = load(f"{resdir}/{d}_hybrid.json")
    if h:
        for i, x in enumerate(h["runs"][: len(runs)]):
            runs[i]["AR-FMF+xQuAD"] = x
    if with_neural:
        nr = load(f"{a.res}/{d}_neural_rank.json")
        if nr:
            for i, x in enumerate(nr["runs"][: len(runs)]):
                runs[i].update(x)
    return r


def table(label, caption, blocks, cols, models):
    lines = []
    for name, runs in blocks:
        ms = [m for m in models if m in runs[0]]
        lines.append(f"\\midrule\\multicolumn{{{len(cols)+1}}}{{c}}{{\\textbf{{{name}}}}}\\\\\\midrule")
        best = {}
        for c, sgn, _ in cols:
            vals = {m: np.mean([r[m][c] for r in runs]) for m in ms if c in runs[0][m]}
            if vals:
                best[c] = (max if sgn > 0 else min)(vals, key=vals.get)
        for m in ms:
            cells = []
            for c, _, _ in cols:
                if c not in runs[0][m]:
                    cells.append("--"); continue
                v = [r[m][c] for r in runs]
                cell = f"{np.mean(v):.4f}$\\pm${np.std(v):.3f}"
                if best.get(c) == m: cell = "\\textbf{" + cell + "}"
                if m == "AR-FMF" and c in runs[0]["MF"]:
                    if ttest_rel(v, [r["MF"][c] for r in runs]).pvalue < 0.05: cell += "$^{*}$"
                cells.append(cell)
            lines.append(f"{LABEL.get(m, m)} & " + " & ".join(cells) + " \\\\")
    head = " & ".join(h for _, _, h in cols)
    return (f"\\begin{{table*}}[t]\\centering\n\\caption{{{caption}}}\\label{{{label}}}\n"
            f"\\resizebox{{\\linewidth}}{{!}}{{\\begin{{tabular}}{{l{'c'*len(cols)}}}\\toprule\nModel & {head}\\\\\n"
            + "\n".join(lines) + "\n\\bottomrule\\end{tabular}}\\end{table*}\n")


FAIR = ["MF", "FairMF", "AR-FMF-centroid", "AR-FMF", "MF+xQuAD", "AR-FMF+xQuAD"]
NOTE = "Mean$\\pm$std over five seeds, $K=10$; best value per dataset in bold; $^{*}$: AR-FMF differs from MF with $p<0.05$ (paired $t$-test)."
# ---- Table: rating-prediction mode (MovieLens)
rating = [(NAMES[d], collect(a.res, d, False)["runs"]) for d in ["ml100k", "ml1m"] if load(f"{a.res}/{d}_runs.json")]
cols_r = [("RMSE", -1, "RMSE$\\downarrow$"), ("MAE", -1, "MAE$\\downarrow$"), ("Recall@K", 1, "Recall@10$\\uparrow$"), ("NDCG@K", 1, "NDCG@10$\\uparrow$"),
          ("SP", -1, "SP$\\downarrow$"), ("UGap", -1, "UGap$\\downarrow$"), ("ExpGap", -1, "ExpGap$\\downarrow$"), ("Cov@K", 1, "Cov@10$\\uparrow$")]
open(f"{a.out}/tables/results_rating.tex", "w").write(table("tab:results_rating",
    "Rating-prediction setting on MovieLens (models trained on the squared rating loss). " + NOTE, rating, cols_r, FAIR))
# ---- Table: top-K ranking setting (all datasets, incl. neural baselines)
ranking = []
for d in ["ml100k", "ml1m", "lastfm"]:
    src = a.res if d == "lastfm" else a.rank
    r = collect(src, d, True)
    if r: ranking.append((NAMES[d], r["runs"]))
cols_k = [("Recall@K", 1, "Recall@10$\\uparrow$"), ("NDCG@K", 1, "NDCG@10$\\uparrow$"), ("SP", -1, "SP$\\downarrow$"),
          ("UGap", -1, "UGap$\\downarrow$"), ("ExpGap", -1, "ExpGap$\\downarrow$"), ("Gini@K", -1, "Gini@10$\\downarrow$"), ("Cov@K", 1, "Cov@10$\\uparrow$")]
open(f"{a.out}/tables/results_ranking.tex", "w").write(table("tab:results_ranking",
    "Top-$K$ ranking setting (MF family trained with the confidence-weighted implicit loss; NeuMF and LightGCN trained for ranking). SP is reported only for the MF family, whose scores share one scale. " + NOTE,
    ranking, cols_k, FAIR + ["NeuMF", "LightGCN"]))

# ---- datasets table
rows = []
for d in ["ml100k", "ml1m", "lastfm"]:
    r = load(f"{a.res}/{d}_runs.json")
    if not r: continue
    s = r["stats"]
    rows.append(f"{NAMES[d]} & {s['users']:,} & {s['items']:,} & {s['interactions']:,} & {s['density_%']:.2f} & {s['feedback'].split(' ')[0]} & {s['active_users']:,}/{s['inactive_users']:,} & {s['popular_items']:,}/{s['longtail_items']:,} \\\\")
open(f"{a.out}/tables/datasets.tex", "w").write(
"""\\begin{table*}[t]\\centering\\caption{Dataset statistics after preprocessing. Groups are computed on the seed-0 training split.}\\label{tab:datasets}
\\resizebox{\\linewidth}{!}{\\begin{tabular}{lrrrrlrr}\\toprule
Dataset & Users & Items & Interactions & Density (\\%) & Feedback & Active/inactive users & Popular/long-tail items\\\\\\midrule
""" + "\n".join(rows) + "\n\\bottomrule\\end{tabular}}\\end{table*}\n")

# ---- hyper-parameter table
rows = []
for d, src, mode in [("ml100k", a.res, "rating"), ("ml1m", a.res, "rating"), ("ml100k", a.rank, "ranking"), ("ml1m", a.rank, "ranking"), ("lastfm", a.res, "ranking")]:
    r = load(f"{src}/{d}_runs.json")
    if not r: continue
    c = r["chosen"]
    rows.append(f"{NAMES[d]} & {mode} & {c['MF']['lam']:g} & {c['FairMF']['gamma']:g} & ({c['AR-FMF-centroid']['alpha']:g}, {c['AR-FMF-centroid']['beta']:g}) & ({c['AR-FMF']['alpha']:g}, {c['AR-FMF']['beta']:g}) & {c['xQuAD']['xlam']:g} \\\\")
open(f"{a.out}/tables/hyper.tex", "w").write(
"""\\begin{table}[t]\\centering\\caption{Hyper-parameters selected on the validation set (seed 0).}\\label{tab:hyper}
\\resizebox{\\columnwidth}{!}{\\begin{tabular}{llccccc}\\toprule
Dataset & Setting & $\\lambda$ & FairMF $\\gamma$ & Centroid $(\\alpha,\\beta)$ & AR-FMF $(\\alpha,\\beta)$ & xQuAD\\\\\\midrule
""" + "\n".join(rows) + "\n\\bottomrule\\end{tabular}}\\end{table}\n")

# ---- sensitivity figure (validation grid, ML-100K, rating mode) as pgfplots
t = load(f"{a.res}/ml100k_tuning.json")
if t:
    g = t["tuning"]["AR-FMF"]
    al = sorted({x["alpha"] for x in g}); be = sorted({x["beta"] for x in g})
    ticks = ",".join(str(i) for i in range(len(al)))
    lab_a = ",".join(f"{v:g}" for v in al); lab_b = ",".join(f"{v:g}" for v in be)
    panels = []
    for k, lab in [("NDCG@K", "NDCG@10"), ("RMSE", "RMSE"), ("SP", "SP"), ("ExpGap", "ExpGap")]:
        rows = []
        for i, aa in enumerate(al):
            for j, bb in enumerate(be):
                v = next(x["res"][k] for x in g if x["alpha"] == aa and x["beta"] == bb)
                rows.append(f"{j} {i} {v:.4f}")
            rows.append("")
        panels.append(f"""\\nextgroupplot[title={{{lab}}}]
\\addplot[matrix plot*, mesh/cols={len(be)}, point meta=explicit] table[meta=v] {{
x y v
""" + "\n".join(rows) + "};")
    open(f"{a.out}/figures/sensitivity.tex", "w").write(f"""% generated by gen_tables.py from ml100k_tuning.json (validation, seed 0)
\\begin{{tikzpicture}}
\\begin{{groupplot}}[group style={{group size=2 by 2, horizontal sep=2.2cm, vertical sep=2.0cm}}, width=5.5cm, height=5.0cm,
  colormap/viridis, colorbar, colorbar style={{width=2mm, font=\\tiny}}, enlargelimits=false,
  xtick={{{ticks}}}, xticklabels={{{lab_b}}}, ytick={{{ticks}}}, yticklabels={{{lab_a}}},
  xlabel={{$\\beta$}}, ylabel={{$\\alpha$}}, tick label style={{font=\\tiny}}, x tick label style={{rotate=60}},
  title style={{font=\\small}}]
""" + "\n".join(panels) + """
\\end{groupplot}
\\end{tikzpicture}
""")
print("done")
