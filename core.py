"""Leakage-controlled labels, features, models and validation. Seed fixed at 42."""
import numpy as np, pandas as pd, warnings
from pathlib import Path
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, FunctionTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import GroupKFold, GridSearchCV, StratifiedKFold
from sklearn.metrics import average_precision_score, brier_score_loss
ROOT=Path(__file__).resolve().parents[1]; SEED=42
CGRID=[0.01,0.1,1,10]
CENSUS=['literacy','urban_share','nonfarm_share','sc_share','st_share','log_pop','electricity','clean_fuel','latrine','internet']
FULL=['log_d0','early_growth','mfg_share','log_nbr']+CENSUS
COMPACT=['log_d0','early_growth','mfg_share','log_nbr','literacy','urban_share']
NINE=['Bihar','Jharkhand','Orissa','Kerala','Karnataka','Uttarakhand','Himachal Pradesh','Jammu And Kashmir','Maharashtra']

def load():
    d=pd.read_csv(ROOT/'data/derived/district_panel.csv'); e=pd.read_csv(ROOT/'data/derived/district_edges.csv')
    pos={c:i for i,c in enumerate(d.censuscode)}
    A=np.zeros((len(d),len(d)),bool)
    for a,b in e.values:
        if a in pos and b in pos: A[pos[a],pos[b]]=A[pos[b],pos[a]]=True
    return d,A

def build(d,t0=2023,window='growth',sector='total',eps=0.0):
    """t0 = FY end year of baseline (31 March t0). Features use FY<=t0 only."""
    S=lambda col,last: sum(d[f'{col}_{y-1-2000}{y-2000}'] for y in range(2022,last+1))
    F=lambda y: d[f'total_{y-1-2000}{y-2000}']
    x=d[['censuscode','state','district','region','population','n_children','literacy','urban_share','nonfarm_share','sc_share','st_share','electricity','clean_fuel','latrine','internet']].copy()
    s0=S(sector,t0); s1=S(sector,2026)
    x['s0']=s0; x['s1']=s1
    x['d0']=1000*s0/d.population; x['d1']=1000*s1/d.population
    x['g']=np.log(x.d1+eps)-np.log(x.d0+eps)
    x['early_growth']=np.log((F(t0)+.5)/(F(t0-1)+.5)) if window=='growth' else 1000*F(t0)/d.population
    x['mfg_share']=S('mfg',t0)/S('total',t0)
    x['log_d0']=np.log(x.d0+1e-3); x['log_pop']=np.log(d.population)
    return x

def labels(x,ref,gq=.80,fq=.50,nq=.80):
    """Thresholds estimated on rows `ref` only, then applied to every row."""
    r=x.iloc[ref]
    th=dict(g=r.g.quantile(gq),n=r.d0.quantile(nq),m=r.d1.quantile(fq))
    c1=(x.g>=th['g']).to_numpy(); c2=(x.d0<th['n']).to_numpy(); c3=(x.d1>=th['m']).to_numpy()
    return (c1&c2&c3).astype(int),c2,th,(c1,c2,c3)

def lag(x,A,hidden=()):
    """Log mean neighbour density at t0. Rows in `hidden` are removed from others' neighbourhoods."""
    v=x.d0.to_numpy(); B=A.copy()
    if len(hidden):
        h=np.zeros(len(x),bool); h[list(hidden)]=True
        B[np.ix_(~h,h)]=False
    n=B.sum(1); m=np.where(n>0,(B@v)/np.maximum(n,1),np.nan)
    return np.log(m+1e-3)

from sklearn.base import BaseEstimator, TransformerMixin
class Winsorize(BaseEstimator,TransformerMixin):
    def fit(self,X,y=None): self.lo_,self.hi_=np.nanpercentile(X,[1,99],axis=0); return self
    def transform(self,X): return np.clip(X,self.lo_,self.hi_)

def make_lr(weight=None):
    return Pipeline([('imp',SimpleImputer(strategy='median')),('win',Winsorize()),('sc',StandardScaler()),
                     ('m',LogisticRegression(max_iter=5000,class_weight=weight))])

def fit(X,y,groups,kind,weight=None):
    if kind=='rf':
        return Pipeline([('imp',SimpleImputer(strategy='median')),('m',RandomForestClassifier(n_estimators=500,min_samples_leaf=5,random_state=SEED,n_jobs=-1))]).fit(X,y),None
    gs=GridSearchCV(make_lr(weight),{'m__C':CGRID},scoring='average_precision',cv=GroupKFold(5))  # inner folds grouped by state
    with warnings.catch_warnings():
        warnings.simplefilter('ignore'); gs.fit(X,y,groups=groups)
    return gs.best_estimator_,gs.best_params_['m__C']

def folds(x,A,scheme,seed=SEED,gq=.8,fq=.5):
    idx=np.arange(len(x))
    if scheme=='random':
        y_all=labels(x,idx,gq,fq)[0]
        for k,(tr,te) in enumerate(StratifiedKFold(5,shuffle=True,random_state=seed).split(idx,y_all)): yield str(k),tr,te,[]
        return
    col='region' if scheme=='loro' else 'state'
    for g in sorted(x[col].unique()):
        te=idx[x[col]==g]; tr=idx[x[col]!=g]
        if scheme.startswith('buf'):
            ring=np.zeros(len(x),bool); front=np.zeros(len(x),bool); front[te]=True
            for _ in range(int(scheme[-1])):
                front=A[front].any(0)&~ring; ring|=front
            tr=tr[~ring[tr]]
        yield g,tr,te,te

SPECS={'Early growth':('rank','early_growth'),'Baseline density':('rank','d0'),'Neighbour density':('rank','log_nbr'),
       'LR density only':('lr',['log_d0']),'LR compact (6)':('lr',COMPACT),'LR full (14)':('lr',FULL),'Random forest (14)':('rf',FULL)}

def run(x,A,scheme,specs=SPECS,gq=.8,fq=.5,seed=SEED,weight=None,keep=None):
    out=[]
    for name,tr,te,hidden in folds(x,A,scheme,seed,gq,fq):
        y,elig,th,_=labels(x,tr,gq,fq)          # training-fold thresholds
        xx=x.copy()
        l_test=lag(x,A); l_train=lag(x,A,hidden) # training lags never see held-out units
        xx['log_nbr']=l_test; xx.loc[xx.index[tr],'log_nbr']=l_train[tr]
        tre=tr[elig[tr]]; tee=te[elig[te]]        # modelling population: non-incumbents
        if len(tee)==0: continue
        base=pd.DataFrame(dict(i=tee,fold=name,y=y[tee],state=x.state.values[tee],district=x.district.values[tee]))
        for mname,(kind,f) in specs.items():
            r=base.copy(); r['model']=mname; r['C']=np.nan
            if kind=='rank':
                v=xx[f].fillna(xx[f].iloc[tre].median())
                r['score']=v.values[tee]
                pl=make_lr().set_params(m__C=1e6).fit(v.values[tre,None],y[tre])  # Platt scaling inside training fold
                r['p']=pl.predict_proba(v.values[tee,None])[:,1]
            else:
                m,C=fit(xx[f].iloc[tre],y[tre],x.state.values[tre],kind,weight)
                r['p']=m.predict_proba(xx[f].iloc[tee])[:,1]; r['score']=r.p; r['C']=C
                if kind=='lr' and keep is not None: keep.append(dict(fold=name,model=mname,C=C,**dict(zip(f,m.named_steps['m'].coef_[0]))))
            r['n_train']=len(tre); r['pos_train']=int(y[tre].sum())
            out.append(r)
    return pd.concat(out,ignore_index=True)

def metrics(y,score,p=None):
    y=np.asarray(y); s=np.asarray(score); n=len(y); P=y.sum()
    o=np.argsort(-s,kind='stable'); k=max(1,int(round(.1*n)))
    m=dict(n=n,pos=int(P),prev=P/n,k10pct=k)
    m['P@10']=y[o[:10]].mean(); m['R@10']=y[o[:10]].sum()/P if P else np.nan
    m['P@10%']=y[o[:k]].mean(); m['R@10%']=y[o[:k]].sum()/P if P else np.nan
    m['Lift@10%']=m['P@10%']/m['prev'] if P else np.nan
    m['PR-AUC']=average_precision_score(y,s) if P else np.nan
    if p is not None: m['Brier']=brier_score_loss(y,p)
    return m

def summarise(res,prob_only=('LR density only','LR compact (6)','LR full (14)','Random forest (14)')):
    rows=[]
    for mn,g in res.groupby('model',sort=False):
        rows.append(dict(model=mn,**metrics(g.y,g.score,g.p)))
    return pd.DataFrame(rows)

def cluster_boot(res,a,b=None,stats=('P@10%','PR-AUC'),B=2000,seed=SEED):
    """State-cluster bootstrap of pooled out-of-fold predictions (paired a-b if b given). No refitting."""
    rng=np.random.default_rng(seed)
    A_=res[res.model==a].reset_index(drop=True); Bm=None if b is None else res[res.model==b].reset_index(drop=True)
    if Bm is not None: assert (A_.i.values==Bm.i.values).all()
    gr=list(A_.groupby('state').indices.values()); vals=[]
    for _ in range(B):
        ix=np.concatenate([gr[j] for j in rng.integers(0,len(gr),len(gr))])
        ma=metrics(A_.y.values[ix],A_.score.values[ix])
        if Bm is not None:
            mb=metrics(Bm.y.values[ix],Bm.score.values[ix]); vals.append([ma[s]-mb[s] for s in stats])
        else: vals.append([ma[s] for s in stats])
    q=np.nanpercentile(vals,[2.5,97.5],axis=0)
    return {s:(q[0,j],q[1,j]) for j,s in enumerate(stats)}

def morans_i(v,W,perm=999,seed=SEED):
    v=np.asarray(v,float); z=v-v.mean(); S=W.sum()
    f=lambda z: len(z)/S*(z@W@z)/(z@z)
    I=f(z); rng=np.random.default_rng(seed)
    sim=np.array([f(rng.permutation(z)) for _ in range(perm)])
    return I,(1+(sim>=I).sum())/(perm+1)
