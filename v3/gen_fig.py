"""pgfplots figures: trade-off curves (Fig. pareto) and adaptive-weight trajectories (Fig. adaptive)."""
import json, os, sys, numpy as np
OUT, FIG = sys.argv[1], sys.argv[2]; os.makedirs(FIG, exist_ok=True)
COL = {"AR-FMF": ("257de0", "*"), "AR-FMF (fixed beta)": ("f47230", "square*"), "xQuAD": ("00b894", "triangle*"),
       "CPFair": ("f2a600", "diamond*"), "FOCF": ("ee7fac", "pentagon*")}
LEG = {"AR-FMF": "AR-FMF (budget $\\rho$)", "AR-FMF (fixed beta)": "AR-FMF, fixed $\\beta$", "xQuAD": "MF+xQuAD", "CPFair": "MF+CPFair", "FOCF": "FOCF"}
panels = [("ml100k", "rating", "MovieLens-100K, rating"), ("ml1m", "rating", "MovieLens-1M, rating"),
          ("ml100k", "ranking", "MovieLens-100K, ranking"), ("ml1m", "ranking", "MovieLens-1M, ranking"), ("lastfm", "ranking", "Last.fm-360K, ranking")]
L = ["\\begin{tikzpicture}", "\\begin{groupplot}[group style={group size=3 by 2, horizontal sep=1.6cm, vertical sep=1.7cm},",
     " width=5.2cm, height=4.4cm, xlabel={CExpGap (lower is fairer)}, ylabel={NDCG@10}, grid=major, grid style={draw=gray!20},",
     " tick label style={font=\\scriptsize, /pgf/number format/fixed}, label style={font=\\scriptsize}, title style={font=\\small},",
     " every axis plot/.append style={line width=1pt, mark size=1.8pt}]"]
first = True; npan = 0
for ds, st, title in panels:
    f = f"{OUT}/{ds}_{st}_pareto.json"
    if not os.path.exists(f): continue
    P = json.load(open(f)); npan += 1
    fa = f"{OUT}/{ds}_{st}_pareto_af.json"
    if os.path.exists(fa): P = [p for p in P if p["method"] != "AR-FMF"] + [p for p in json.load(open(fa)) if p["method"] == "AR-FMF"]
    L.append(f"\\nextgroupplot[title={{{title}}}" + (", legend to name=paretoleg, legend columns=1, legend style={font=\\scriptsize, draw=none}" if first else "") + "]")
    for meth, (c, mk) in COL.items():
        pts = [p for p in P if p["method"] == meth]
        if not pts: continue
        if meth == "AR-FMF (fixed beta)": pts = sorted(pts, key=lambda p: p["knob"])
        coords = " ".join(f"({p['CExpGap']:.4f},{p['NDCG@K']:.4f})" for p in pts)
        L.append(f"\\addplot[color={{rgb,255:red,{int(c[0:2],16)};green,{int(c[2:4],16)};blue,{int(c[4:6],16)}}}, mark={mk}] coordinates {{{coords}}};")
        if first: L.append(f"\\addlegendentry{{{LEG[meth]}}}")
    mf = [p for p in P if p["method"] == "MF"][0]
    L.append(f"\\addplot[only marks, mark=o, mark size=3pt, black, line width=1.2pt] coordinates {{({mf['CExpGap']:.4f},{mf['NDCG@K']:.4f})}};")
    if first: L.append("\\addlegendentry{MF}")
    # label AR-FMF rho=0.6 point
    r6 = [p for p in P if p["method"] == "AR-FMF" and abs(p["knob"] - 0.6) < 1e-9]
    if r6: L.append(f"\\node[font=\\tiny, anchor=south west] at (axis cs:{r6[0]['CExpGap']:.4f},{r6[0]['NDCG@K']:.4f}) {{$\\rho{{=}}0.6$}};")
    first = False
cc, rr = (npan - 1) % 3 + 1, (npan - 1) // 3 + 1
L += ["\\end{groupplot}", f"\\node[anchor=west] at ($(group c{cc}r{rr}.east)+(1.2cm,0)$) {{\\pgfplotslegendfromname{{paretoleg}}}};" if npan % 3 else f"\\node at ($(group c2r{rr}.south)+(0,-1.3cm)$) {{\\pgfplotslegendfromname{{paretoleg}}}};", "\\end{tikzpicture}"]
open(f"{FIG}/pareto.tex", "w").write("\n".join(L))

# adaptive trajectories: seed-0 run of AR-FMF per dataset/setting
L = ["\\begin{tikzpicture}", "\\begin{groupplot}[group style={group size=2 by 1, horizontal sep=1.8cm}, width=6.2cm, height=4.4cm, xlabel={ALS iteration},",
     " grid=major, grid style={draw=gray!20}, tick label style={font=\\scriptsize}, label style={font=\\scriptsize}, title style={font=\\small}, every axis plot/.append style={line width=1pt}]"]
cols = ["257de0", "f47230", "00b894", "f2a600", "ee7fac"]
for st, title, key, ylab in [("rating", "Rating setting: item weight $\\beta$", "beta", "$\\beta$"), ("ranking", "Ranking setting: item exponent $\\beta$", "beta", "$\\beta$")]:
    L.append(f"\\nextgroupplot[title={{{title}}}, ylabel={{{ylab}}}" + (", ymode=log" if st == "rating" else "") + ", legend style={font=\\scriptsize, draw=none, fill=none}, legend pos=" + ("south east" if st == "rating" else "south east") + "]")
    j = 0
    for ds, name in [("ml100k", "ML-100K"), ("ml1m", "ML-1M"), ("lastfm", "Last.fm")]:
        f = f"{OUT}/{ds}_{st}_runs_af.json"
        if not os.path.exists(f): f = f"{OUT}/{ds}_{st}_runs.json"
        if not os.path.exists(f): continue
        R = json.load(open(f))
        if "0" not in R or "ARFMF" not in R["0"]: continue
        tr = R["0"]["ARFMF"]["info"]["trace"]
        vals = [max(t[key], 1e-2) if st == "rating" else t[key] for t in tr]
        c = cols[j]; j += 1
        L.append(f"\\addplot[color={{rgb,255:red,{int(c[0:2],16)};green,{int(c[2:4],16)};blue,{int(c[4:6],16)}}}] coordinates {{" + " ".join(f"({i+1},{v:.4f})" for i, v in enumerate(vals)) + "};")
        L.append(f"\\addlegendentry{{{name}}}")
L += ["\\end{groupplot}", "\\end{tikzpicture}"]
open(f"{FIG}/adaptive.tex", "w").write("\n".join(L))
print("ok")
