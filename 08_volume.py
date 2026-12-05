# Post hoc: predict new registrations per 1,000, FY2023-24..2025-26, from data up to 31 Mar 2023; leave-one-state-out.
import numpy as np, pandas as pd
from scipy.stats import spearmanr
from sklearn.linear_model import RidgeCV, LinearRegression
from sklearn.ensemble import RandomForestRegressor
from sklearn.pipeline import make_pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
d=pd.read_csv('data/derived/district_model_table.csv')
y=np.log(d.d1-d.d0).values
F=['log_d0','early_growth','mfg_share','log_nbr','literacy','urban_share','nonfarm_share','sc_share','st_share','log_pop','electricity','clean_fuel','latrine','internet']
M={'Past density only':(['log_d0'],lambda:LinearRegression()),
   'Past density + early growth':(['log_d0','early_growth'],lambda:LinearRegression()),
   'Ridge (14 features)':(F,lambda:RidgeCV(alphas=np.logspace(-2,3,20))),
   'Random forest (14)':(F,lambda:RandomForestRegressor(n_estimators=500,min_samples_leaf=5,random_state=42,n_jobs=2))}
P={}
for n,(f,m) in M.items():
    p=np.zeros(len(d))
    for s in d.state.unique():
        te=(d.state==s).values
        P_=make_pipeline(SimpleImputer(strategy='median'),StandardScaler(),m()).fit(d.loc[~te,f],y[~te]); p[te]=P_.predict(d.loc[te,f])
    P[n]=p
def met(p,i):
    yy,pp,st=y[i],p[i],d.state.values[i]
    r2=1-((yy-pp)**2).sum()/((yy-yy.mean())**2).sum()
    k=len(i)//5; hit=len(set(np.argsort(-yy)[:k])&set(np.argsort(-pp)[:k]))/k
    g=pd.DataFrame(dict(s=st,y=yy,p=pp)); g=g-0 if False else g
    yc=g.y-g.groupby('s').y.transform('mean'); pc=g.p-g.groupby('s').p.transform('mean')
    return r2,spearmanr(yy,pp)[0],hit,spearmanr(yc,pc)[0]
states=d.state.unique(); idx={s:np.where(d.state.values==s)[0] for s in states}
rng=np.random.default_rng(42); draws=[np.concatenate([idx[s] for s in rng.choice(states,len(states))]) for _ in range(2000)]
B={n:np.array([met(p,i) for i in draws]) for n,p in P.items()}
rows=[]
for n,p in P.items():
    v=met(p,np.arange(len(d)))
    for j,k in enumerate(['R2','rank_corr','top20pct_hit','within_state_rank_corr']):
        lo,hi=np.percentile(B[n][:,j],[2.5,97.5]); dl,dh=np.percentile(B[n][:,j]-B['Past density only'][:,j],[2.5,97.5])
        rows.append(dict(model=n,metric=k,value=v[j],lo=lo,hi=hi,gain_over_density_lo=dl,gain_over_density_hi=dh))
r=pd.DataFrame(rows); r.to_csv('outputs/tables/volume_loso.csv',index=False); print(len(d)); print(r.round(3).to_string(index=False))

# --- robustness ---
from sklearn.model_selection import KFold
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
pan=pd.read_csv('data/derived/district_panel.csv').set_index('censuscode').loc[d.censuscode]
extra=[]
# (a) ranking by past density alone needs no training: each later year separately
for yr in ['2324','2425','2526']:
    v=pan[f'total_{yr}'].values/d.population.values*1000
    k=len(d)//5; extra.append(dict(check=f'past density rank vs FY20{yr[:2]}-{yr[2:]}',rank_corr=spearmanr(d.d0,v)[0],top20pct_hit=len(set(np.argsort(-v)[:k])&set(np.argsort(-d.d0.values)[:k]))/k))
# (b) random 5-fold, 20 splits
for n,(f,m) in M.items():
    vals=[]
    for sd in range(100):
        p=np.zeros(len(d))
        for tr,te in KFold(5,shuffle=True,random_state=sd).split(d):
            p[te]=make_pipeline(SimpleImputer(strategy='median'),StandardScaler(),m()).fit(d.loc[tr,f],y[tr]).predict(d.loc[te,f])
        vals.append(met(p,np.arange(len(d))))
    v=np.mean(vals,0); extra.append(dict(check=f'random 5-fold mean of 100: {n}',R2=v[0],rank_corr=v[1],top20pct_hit=v[2]))
# (c) typical error, LOSO
for n,p in P.items(): extra.append(dict(check=f'LOSO median abs pct error: {n}',median_ape=np.median(np.abs(np.exp(p-y)-1))))
# (d) by state (20+ districts), past density rank
for s,g in d.assign(v=np.exp(y)).groupby('state'):
    if len(g)>=20: extra.append(dict(check=f'state: {s}',n=len(g),rank_corr=spearmanr(g.d0,g.v)[0]))
e=pd.DataFrame(extra); e.to_csv('outputs/tables/volume_checks.csv',index=False); print(e.round(3).to_string(index=False))
pd.DataFrame(dict(censuscode=d.censuscode,state=d.state,district=d.district,actual=np.exp(y),**{n:np.exp(p) for n,p in P.items()})).to_csv('outputs/tables/volume_predictions.csv',index=False)
plt.rcParams.update({'font.family':'serif','font.size':8})
fig,ax=plt.subplots(figsize=(3.4,3.0)); a=np.exp(y); b=np.exp(P['Past density only'])
ax.scatter(b,a,s=5,alpha=.5); lim=[min(a.min(),b.min()),max(a.max(),b.max())]; ax.plot(lim,lim,'k--',lw=.8)
ax.set(xscale='log',yscale='log',xlabel='Predicted new registrations per 1,000',ylabel='Observed, FY2023-24 to FY2025-26')
fig.tight_layout(); fig.savefig('outputs/figures/fig6_volume.png',dpi=300)
