import sys, os; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import *
from scipy.stats import spearmanr
rows = []
for ds in ["ml100k", "ml1m", "lastfm"]:
    df = load(ds); nU, nI = df.user.nunique(), df.item.nunique(); lf = ds == "lastfm"
    tr, va, te = D.split_per_user(df, seed=0); ug, ig = D.make_groups(tr, nU, nI)
    x = np.log1p(tr.rating) if lf else tr.rating
    t = tr.assign(x=x)
    mu = t.groupby("user").x.mean().reindex(range(nU)).values; mi = t.groupby("item").x.mean().reindex(range(nI)).values
    nu = np.bincount(tr.user, minlength=nU); ni = np.bincount(tr.item, minlength=nI)
    ok = ~np.isnan(mi)
    r = dict(ds=ds, ua=np.nanmean(mu[ug == 1]), ui=np.nanmean(mu[ug == 0]), ip=np.nanmean(mi[ig == 1]), il=np.nanmean(mi[(ig == 0) & ok]),
             rho_u=spearmanr(nu, mu, nan_policy="omit").statistic, rho_i=spearmanr(ni[ok], mi[ok]).statistic)
    rows.append(r); print({k: (round(v, 3) if not isinstance(v, str) else v) for k, v in r.items()})
