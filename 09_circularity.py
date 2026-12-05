# Post hoc: how much of the concentration result depends on the shared 2011 population denominator; flow baseline; horizon.
import numpy as np, pandas as pd
from scipy.stats import spearmanr, pearsonr
d=pd.read_csv('data/derived/district_model_table.csv')
pan=pd.read_csv('data/derived/district_panel.csv').set_index('censuscode').loc[d.censuscode].reset_index()
N=d.population.values.astype(float); ln=np.log(N)
S0=(pan.total_2122+pan.total_2223).values.astype(float); F=pan.total_2223.values.astype(float)
New=(pan.total_2324+pan.total_2425+pan.total_2526).values.astype(float)
assert np.allclose(S0/N*1000,d.d0) and np.allclose(New/N*1000,d.d1-d.d0)
st=d.state.values; states=np.unique(st); idx={s:np.where(st==s)[0] for s in states}
def resid(v,i,within=False):
    X=np.c_[np.ones(len(i)),ln[i]]
    if within: X=np.c_[ln[i],pd.get_dummies(st[i]).values.astype(float)]
    return v[i]-X@np.linalg.lstsq(X,v[i],rcond=None)[0]
def hit(a,b):
    k=len(a)//5; return len(set(np.argsort(-a,kind='stable')[:k])&set(np.argsort(-b,kind='stable')[:k]))/k
def loso(cols,y):
    X=np.c_[np.ones(len(y)),*cols]; p=np.zeros(len(y))
    for s in states:
        te=st==s; p[te]=X[te]@np.linalg.lstsq(X[~te],y[~te],rcond=None)[0]
    return p
r2=lambda y,p:1-((y-p)**2).sum()/((y-y.mean())**2).sum()
ls0,lf,lnew=np.log(S0),np.log(F),np.log(New); a,b,c=ls0-ln,lf-ln,lnew-ln
def stats(i):
    o={}
    for nm,x,xr in [('stock',ls0,a),('flow',lf,b)]:
        o[f'{nm}: per resident, rank corr']=spearmanr(xr[i],c[i])[0]
        o[f'{nm}: per resident, top-fifth hit']=hit(c[i],xr[i])
        o[f'{nm}: counts, rank corr']=spearmanr(x[i],lnew[i])[0]
        u,v=resid(xr,i),resid(c,i)
        o[f'{nm}: controlling log population, rank corr']=spearmanr(u,v)[0]
        o[f'{nm}: controlling log population, partial r']=pearsonr(u,v)[0]
        o[f'{nm}: controlling log population, top-fifth hit']=hit(v,u)
        u,v=resid(xr,i,True),resid(c,i,True)
        o[f'{nm}: controlling log population and state, rank corr']=spearmanr(u,v)[0]
    o['population only: counts, rank corr']=spearmanr(ln[i],lnew[i])[0]
    return o
full=stats(np.arange(len(d)))
rng=np.random.default_rng(42)
B=pd.DataFrame([stats(np.concatenate([idx[s] for s in rng.choice(states,len(states))])) for _ in range(2000)])
r=pd.DataFrame([dict(check=k,value=v,lo=B[k].quantile(.025),hi=B[k].quantile(.975)) for k,v in full.items()])
r.to_csv('outputs/tables/circularity.csv',index=False); print(r.round(3).to_string(index=False))
rows=[]
for nm,cols in [('population only',[ln]),('population + past stock',[ln,ls0]),('population + recent flow',[ln,lf])]:
    p=loso(cols,lnew); rows.append(dict(model=nm,target='log new registrations (counts)',R2=r2(lnew,p),rank_corr=spearmanr(p,lnew)[0],top20pct_hit=hit(lnew,p),median_ape=np.median(np.abs(np.exp(p-lnew)-1))))
for nm,x in [('past stock per resident',a),('recent flow (FY2022-23) per resident',b)]:
    p=loso([x],c); rows.append(dict(model=nm,target='log new registrations per 1,000',R2=r2(c,p),rank_corr=spearmanr(p,c)[0],top20pct_hit=hit(c,p),median_ape=np.median(np.abs(np.exp(p-c)-1))))
    for y in ['2324','2425','2526']:
        t=np.log(pan[f'total_{y}'].values/N); p=loso([x],t)
        rows.append(dict(model=nm,target=f'year {y}',R2=r2(t,p),rank_corr=spearmanr(p,t)[0],top20pct_hit=hit(t,p),median_ape=np.median(np.abs(np.exp(p-t)-1))))
q=pd.DataFrame(rows); q.to_csv('outputs/tables/circularity_loso.csv',index=False); print(q.round(3).to_string(index=False))

# intervals and random-split R2 for the recent-flow baseline; annexure FY2021-22 column sums
from sklearn.model_selection import KFold
p=loso([b],c)
def m(i): y,q=c[i],p[i]; return r2(y,q),spearmanr(y,q)[0],hit(y,q)
rng=np.random.default_rng(42); M=np.array([m(np.concatenate([idx[s] for s in rng.choice(states,len(states))])) for _ in range(2000)])
rv=[]
for sd in range(100):
    q=np.zeros(len(c))
    for tr,te in KFold(5,shuffle=True,random_state=sd).split(b):
        k=np.polyfit(b[tr],c[tr],1); q[te]=np.polyval(k,b[te])
    rv.append(r2(c,q))
v=m(np.arange(len(c)))
f=pd.DataFrame([dict(metric=n,value=v[j],lo=np.quantile(M[:,j],.025),hi=np.quantile(M[:,j],.975)) for j,n in enumerate(['R2','rank_corr','top20pct_hit'])]+[dict(metric='random100_R2',value=np.mean(rv)),dict(metric='median_ape',value=np.median(np.abs(np.exp(p-c)-1)))])
f.to_csv('outputs/tables/flow_baseline.csv',index=False); print(f.round(3).to_string(index=False))
for col in ['micro_2122','small_2122','medium_2122','total_2122']:
    if col in pan: print(col,int(pan[col].sum()))
