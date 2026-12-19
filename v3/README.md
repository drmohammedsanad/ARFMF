# AR-FMF v3 (Array revision, round 3)

Round-3 code. Uses `../v2` (data loaders, metrics, xQuAD) and `../data`.

* `mf3.py` - biased ALS MF / iALS; AR-FMF value-anchored calibration regularisers (explicit), amount-normalised confidences (implicit), dual-ascent adaptive weights; R2 global level-parity regulariser kept as ablation.
* `adaptive.py` - validation disparity monitors used by the adaptive weights.
* `common.py` - data loading, value strata, amount-only fairness metrics (CSP, CalGap, CExpGap, Yao-Huang unfairness).
* `baselines3.py` - EASE, LightGCN, SimGCL, NeuMF, BPR-MF, PDA, FOCF, CPFair re-ranking.
* `tune_base.py DATASET MODEL` - validation tuning of ranking baselines -> `tuning/`.
* `run3.py --dataset D --setting rating|ranking --models ...` - tuning of MF-family/re-rankers + 5-seed test runs -> `out/`.
