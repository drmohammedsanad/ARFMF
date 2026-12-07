import json,sys,numpy as np
from scipy.stats import ttest_rel
d=json.load(open(sys.argv[1]))
print(d['chosen'], 'seeds', len(d['runs']))
ms=list(d['runs'][0]); keys=['RMSE','MAE','Recall@K','NDCG@K','SP','UGap','ExpGap','Gini@K','Cov@K']
for m in ms:
    print(m.ljust(16),' '.join(f"{k}={np.mean([r[m][k] for r in d['runs']]):.4f}±{np.std([r[m][k] for r in d['runs']]):.4f}" for k in keys if k in d['runs'][0][m]))
for base in ['MF','FairMF']:
  print('AR-FMF vs',base, {k: round(ttest_rel([r['AR-FMF'][k] for r in d['runs']],[r[base][k] for r in d['runs']]).pvalue,4) for k in ['RMSE','NDCG@K','SP','ExpGap','UGap'] if k in d['runs'][0]['AR-FMF']})
