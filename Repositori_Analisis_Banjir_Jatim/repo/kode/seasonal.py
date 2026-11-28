import sys, numpy as np, pandas as pd
sys.path.insert(0,'pipeline'); sys.path.insert(0,'/tmp/claude-0/-home-claude/941dd804-d504-51d1-b6cc-f80e0cd88d93/scratchpad/pipeline')
import run_pipeline as rp, run_extra as rx
from sklearn.model_selection import StratifiedKFold
from sklearn.base import clone
df=rp.build_table('hasil/data'); F=rp.features(df)
best,thr,bp=rx.fit_model('XGBoost',df,F,42,10)
X,y=df[F],df['banjir']; oof=np.zeros(len(y))
for t,e in StratifiedKFold(5,shuffle=True,random_state=42).split(X,y):
    oof[e]=clone(best).fit(X.iloc[t],y.iloc[t]).predict_proba(X.iloc[e])[:,1]
df['prob_oof']=oof
df[['kabupaten_kota','bulan_num','tahun','banjir','prob_oof']].to_csv('newmap/oof_baris.csv',index=False)
print(bp, flush=True)
