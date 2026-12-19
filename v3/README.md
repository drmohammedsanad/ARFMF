# AR-FMF v3 (Array revision, round 3)

Round-3 code. Uses `../v2` (data loaders, metrics, xQuAD) and `../data`.

* `mf3.py` - biased ALS MF / iALS; AR-FMF value-anchored calibration regularisers (explicit), amount-normalised confidences (implicit), dual-ascent adaptive weights; R2 global level-parity regulariser kept as ablation.
* `adaptive.py` - validation disparity monitors used by the adaptive weights.
* `common.py` - data loading, value strata, amount-only fairness metrics (CSP, CalGap, CExpGap, Yao-Huang unfairness).
* `baselines3.py` - EASE, LightGCN, SimGCL, NeuMF, BPR-MF, PDA, FOCF, CPFair re-ranking.
* `tune_base.py DATASET MODEL` - validation tuning of ranking baselines -> `tuning/`.
* `run3.py --dataset D --setting rating|ranking --models ...` - tuning of MF-family/re-rankers + 5-seed test runs -> `out/`.
* `pareto.py` - fairness-accuracy curves over each method's parameter range -> `out/*_pareto*.json`.
* `avstats.py` - amount-vs-value statistics (Table 5).
* `gen3.py`, `gen_fig.py`, `summ.py` - LaTeX tables, figures and summaries from `out/`.

## Results

`out/` holds the 5-seed test results used in the paper (`*_runs_af.json`: AR-FMF with adaptive weights and accuracy floor; `*_runs_nn*.json`: neural/linear ranking baselines; `pc/`: ML-1M LightGCN and SimGCL runs). `tuning/` holds the validation searches of the baselines.

## Data

MovieLens-100K and MovieLens-1M are in `../data`. Last.fm uses a 5k-user sample of the Last.fm-1K play counts (`lastfm_5k_sample.csv`), which is not in the repository because of its size; set `ARFMF_DATA` to the folder that holds it.

## Example

```
pip install -r ../v2/requirements.txt torch
python run3.py --dataset ml100k --setting rating --models MF,ARFMF,ARFMF-grid,ARFMF-R2,FOCF,xQuAD,CPFair,ARFMF+xQuAD
python tune_base.py ml100k LightGCN
```
