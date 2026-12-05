"""Final-revision analyses. Specified after the main results were known; only H1 and H3 are designated primary."""
import time, warnings, sys
from joblib import Parallel, delayed
from scipy.stats import rankdata, norm, spearmanr
from sklearn.model_selection import StratifiedKFold
from core import *
OUT=ROOT/'outputs/tables'; T0=time.time()
d,A=load(); x=build(d); idx=np.arange(len(x))
YF,ELF,_,_=labels(x,idx)                       # common (full-sample) label and pool
def save(t,n): t.to_csv(OUT/f'{n}.csv',index=False); print(f'\n## {n} ({time.time()-T0:.0f}s)\n'+t.round(4).to_string(index=False),flush=True)

def ap(y,s):
    """Average precision with tied scores handled as one threshold (as scikit-learn)."""
    P=y.sum()
    if P==0: return np.nan
    o=np.argsort(-s,kind='stable'); y=y[o]; s=s[o]
    last=np.r_[np.flatnonzero(np.diff(s)),len(s)-1]; tp=np.cumsum(y)[last]
    return float(np.sum(np.diff(np.r_[0,tp])*tp/(last+1))/P)

def run_units(scheme,xx=x,seed=SEED,specs=SPECS,labfn=None,groups_state=None,rf_jobs=1):
    """As core.run, but keeps predictions for every held-out district so any label can score them."""
    labfn=labfn or (lambda z,tr: labels(z,tr)[:2])
    out=[]
    for name,tr,te,hidden in folds(xx,A,scheme,seed):
        y,el=labfn(xx,tr); z=xx.copy()
        z['log_nbr']=lag(xx,A); z.loc[z.index[tr],'log_nbr']=lag(xx,A,hidden)[tr]
        tre=tr[el[tr]]
        for mn,(kind,f) in specs.items():
            if kind=='rank':
                v=z[f].fillna(z[f].iloc[tre].median()).values
                pl=make_lr().set_params(m__C=1e6).fit(v[tre,None],y[tre]); score=v[te]; p=pl.predict_proba(v[te,None])[:,1]; C=np.nan
            else:
                if kind=='rf':
                    m=Pipeline([('imp',SimpleImputer(strategy='median')),('m',RandomForestClassifier(n_estimators=500,min_samples_leaf=5,random_state=SEED,n_jobs=rf_jobs))]).fit(z[f].iloc[tre],y[tre]); C=np.nan
                else: m,C=fit(z[f].iloc[tre],y[tre],xx.state.values[tre],kind)
                p=m.predict_proba(z[f].iloc[te])[:,1]; score=p
            out.append(pd.DataFrame(dict(i=te,fold=name,model=mn,score=score,p=p,C=C,y=y[te],el=el[te])))
    r=pd.concat(out,ignore_index=True); r['state']=xx.state.values[r.i]; r['y_common']=YF[r.i]; r['el_common']=ELF[r.i]
    return r

def own(r): return r[r.el]
def common(r): return r[r.el_common].assign(y=lambda t:t.y_common)

def states_boot(n_states,B,seed=SEED):
    rng=np.random.default_rng(seed); return rng.integers(0,n_states,(B,n_states))
STATES=sorted(x.state.unique()); DRAWS=states_boot(len(STATES),2000)
def by_state_index(g):
    s=g.state.values; return [np.flatnonzero(s==k) for k in STATES]
def boot_ap(g,draws=DRAWS):
    gi=by_state_index(g); y=g.y.values; s=g.score.values
    return np.array([ap(y[ix],s[ix]) for ix in (np.concatenate([gi[j] for j in row]) for row in draws)])
q=lambda v:np.nanpercentile(v,[2.5,97.5])

def main():
    # A. schemes with all-unit predictions
    R={s:run_units(s,rf_jobs=2) for s in ['random','loso','loro','buf1','buf2']}
    for s,r in R.items():
        old=pd.read_csv(OUT/f'oof_{s}.csv'); new=own(r)
        m=old.merge(new,on=['i','model'],suffixes=('','_n')); assert len(m)==len(old)==len(new) and np.allclose(m.score,m.score_n) and (m.y==m.y_n).all(),s
        r.to_csv(OUT/f'units_{s}.csv',index=False)
    print('all-unit runs reproduce main predictions',time.time()-T0,flush=True)
    # B. 100 repeated stratified random splits
    reps=Parallel(n_jobs=2)(delayed(run_units)('random',seed=k) for k in range(100))
    pd.concat([r.assign(seed=k) for k,r in enumerate(reps)]).to_csv(OUT/'units_random100.csv.gz',index=False)
    print('100 splits done',time.time()-T0,flush=True)
    rows=[]; gaps=[]; main_rows=[]
    for lab,view in [('fold',own),('common',common)]:
        for mn in SPECS:
            gs=[view(r[r.model==mn]) for r in reps]
            mets=pd.DataFrame([metrics(g.y,g.score,g.p) for g in gs])
            boots=np.nanmean([boot_ap(g) for g in gs],axis=0)
            lo,hi=q(boots)
            rows.append(dict(labels=lab,model=mn,**mets.mean().to_dict(),AP_sd=mets['PR-AUC'].std(),AP_p2_5=mets['PR-AUC'].quantile(.025),AP_p97_5=mets['PR-AUC'].quantile(.975),AP_state_lo=lo,AP_state_hi=hi,seed42_AP=ap(view(R['random'].query('model==@mn')).y.values,view(R['random'].query('model==@mn')).score.values)))
            for s in ['random','loso','loro','buf1','buf2']:
                g=view(R[s][R[s].model==mn]); b=boot_ap(g); m=metrics(g.y,g.score,g.p)
                main_rows.append(dict(labels=lab,scheme=s,model=mn,**m,AP_lo=q(b)[0],AP_hi=q(b)[1]))
                if s!='random':
                    gaps.append(dict(labels=lab,model=mn,versus=s,random_mean_AP=mets['PR-AUC'].mean(),other_AP=m['PR-AUC'],gap=mets['PR-AUC'].mean()-m['PR-AUC'],lo=q(boots-b)[0],hi=q(boots-b)[1]))
    save(pd.DataFrame(rows),'random100'); save(pd.DataFrame(gaps),'gap100'); save(pd.DataFrame(main_rows),'main_ci_all')
    # paired H1 on both labels (no refit)
    rows=[]
    for lab,view in [('fold',own),('common',common)]:
        for s in ['loso','loro','buf1','buf2']:
            e=view(R[s][R[s].model=='Early growth'])
            for mn in ['LR compact (6)','LR full (14)','Random forest (14)']:
                g=view(R[s][R[s].model==mn]); diff=boot_ap(g)-boot_ap(e)
                rows.append(dict(labels=lab,scheme=s,model=mn,dAP=ap(g.y.values,g.score.values)-ap(e.y.values,e.score.values),lo=q(diff)[0],hi=q(diff)[1]))
    save(pd.DataFrame(rows),'paired_vs_early')

    # C. refit-based state-cluster bootstrap for the two primary contrasts (C fixed)
    L=R['loso']; Cfold=L[L.model=='LR full (14)'].groupby('fold').C.first().to_dict()
    Crand=float(R['random'][R['random'].model=='LR full (14)'].C.mode()[0])
    def one(b,row):
        ids=np.concatenate([idx[x.state.values==STATES[j]] for j in row]); xb=x.iloc[ids]
        res={}
        def fitpred(tr,te,C,hidden):
            y,el,_,_=labels(x,ids[tr]); ytr=y[ids[tr]]; keep=el[ids[tr]]
            lt=lag(x,A,np.unique(ids[te]) if hidden else ())
            la=lag(x,A)
            Xtr=x.iloc[ids[tr]][keep].copy(); Xtr['log_nbr']=lt[ids[tr]][keep]
            Xte=x.iloc[ids[te]].copy(); Xte['log_nbr']=la[ids[te]]
            if ytr[keep].sum()<2: return None
            m=make_lr().set_params(m__C=C).fit(Xtr[FULL],ytr[keep]); k=el[ids[te]]
            return y[ids[te]][k],m.predict_proba(Xte[FULL])[k,1],y[ids[tr]][keep],x.early_growth.values[ids[te]][k]
        pos=np.arange(len(ids)); st=x.state.values[ids]; Y=[];S=[];E=[]
        for s in np.unique(st):
            o=fitpred(pos[st!=s],pos[st==s],Cfold[s],True)
            if o: Y.append(o[0]);S.append(o[1]);E.append(o[3])
        Y,S,E=map(np.concatenate,(Y,S,E)); lo_ap=ap(Y,S); h1=lo_ap-ap(Y,E)
        uniq=np.unique(ids); rr=[]
        for k in range(10):
            fo=np.empty(len(x),int)
            for f,(_,te) in enumerate(StratifiedKFold(5,shuffle=True,random_state=1000*b+k).split(uniq,YF[uniq])): fo[uniq[te]]=f
            Y=[];S=[]
            for f in range(5):   # all copies of a district stay in one fold
                o=fitpred(pos[fo[ids]!=f],pos[fo[ids]==f],Crand,False)
                if o: Y.append(o[0]);S.append(o[1])
            rr.append(ap(np.concatenate(Y),np.concatenate(S)))
        return h1,np.mean(rr)-lo_ap
    v=np.array(Parallel(n_jobs=2)(delayed(one)(b,row) for b,row in enumerate(DRAWS[:500])))
    h=pd.read_csv(OUT/'paired_vs_early.csv').query("labels=='fold' and scheme=='loso' and model=='LR full (14)'").iloc[0]
    g=pd.read_csv(OUT/'gap100.csv').query("labels=='fold' and versus=='loso' and model=='LR full (14)'").iloc[0]
    save(pd.DataFrame([dict(contrast='H1: LOSO full LR minus early growth',estimate=h.dAP,norefit_lo=h.lo,norefit_hi=h.hi,refit_lo=q(v[:,0])[0],refit_hi=q(v[:,0])[1],refit_median=np.nanmedian(v[:,0]),reps=len(v)),
                       dict(contrast='H3: random (mean of splits) minus LOSO, full LR',estimate=g.gap,norefit_lo=g.lo,norefit_hi=g.hi,refit_lo=q(v[:,1])[0],refit_hi=q(v[:,1])[1],refit_median=np.nanmedian(v[:,1]),reps=len(v))]),'primary_refit')

    # D. state-preserving permutation nulls
    rng=np.random.default_rng(SEED); rows=[]
    for mn in SPECS:
        g=own(L[L.model==mn]); y=g.y.values; s=g.score.values; gi=[i for i in by_state_index(g) if len(i)]
        null=np.empty(10000)
        for b in range(len(null)):
            yp=y.copy()
            for i in gi: yp[i]=rng.permutation(y[i])
            null[b]=ap(yp,s)
        o=ap(y,s); rows.append(dict(test='scores fixed',model=mn,observed=o,null_median=np.median(null),null_p2_5=q(null)[0],null_p97_5=q(null)[1],p_upper=(1+(null>=o).sum())/(1+len(null)),perms=len(null)))
    pool=idx[ELF]; xl=x.copy()
    def loso_fixed(y):
        S=np.full(len(x),np.nan)
        for s in STATES:
            te=idx[x.state.values==s]; tr=idx[(x.state.values!=s)&ELF]; z=x.copy()
            z['log_nbr']=lag(x,A); z.loc[tr,'log_nbr']=lag(x,A,te)[tr]
            S[te]=make_lr().set_params(m__C=Cfold[s]).fit(z[FULL].iloc[tr],y[tr]).predict_proba(z[FULL].iloc[te])[:,1]
        return ap(y[pool],S[pool])
    def permuted(k):
        r=np.random.default_rng(k); yp=YF.copy()
        for s in STATES:
            i=pool[x.state.values[pool]==s]; yp[i]=r.permutation(YF[i])
        return loso_fixed(yp)
    obs=loso_fixed(YF); null=np.array(Parallel(n_jobs=2)(delayed(permuted)(k) for k in range(1000)))
    rows.append(dict(test='refit, common label, C fixed',model='LR full (14)',observed=obs,null_median=np.median(null),null_p2_5=q(null)[0],null_p97_5=q(null)[1],p_upper=(1+(null>=obs).sum())/1001,perms=1000))
    save(pd.DataFrame(rows),'permutation')

    # E. simulated minimum detectable PR-AUC advantage over early growth (LOSO pool)
    e=own(L[L.model=='Early growth']); f=own(L[L.model=='LR full (14)'])
    rho=spearmanr(e.score,f.score).statistic; y=e.y.values; es=e.score.values
    z=norm.ppf((rankdata(es)-.5)/len(es)); gi=by_state_index(e); base=ap(y,es)
    def power(lam,k):
        r=np.random.default_rng(k)
        s=rho*z+np.sqrt(1-rho**2)*r.standard_normal(len(z))+lam*y
        eff=ap(y,s)-base
        draw=r.integers(0,len(gi),len(gi)); world=np.concatenate([gi[j] for j in draw])
        # blocks of the simulated world: one per drawn state
        blocks=[]; start=0
        for j in draw: blocks.append(np.arange(start,start+len(gi[j]))); start+=len(gi[j])
        yw,sw,ew=y[world],s[world],es[world]
        diff=[]
        for _ in range(500):
            ix=np.concatenate([blocks[j] for j in r.integers(0,len(blocks),len(blocks))])
            diff.append(ap(yw[ix],sw[ix])-ap(yw[ix],ew[ix]))
        return eff,np.nanpercentile(diff,2.5)>0
    rows=[]
    for lam in [0,.5,1,1.5,2,2.5,3,3.5,4]:
        o=np.array(Parallel(n_jobs=2)(delayed(power)(lam,k) for k in range(400)),float)
        rows.append(dict(signal=lam,mean_PRAUC_advantage=o[:,0].mean(),power=o[:,1].mean(),sims=400,score_rank_corr=rho,baseline_AP=base))
    save(pd.DataFrame(rows),'power')

    # F. within-state AUC by state and jackknife (post hoc)
    def auc_parts(h):
        a=h.score.values[h.y.values==1]; b=h.score.values[h.y.values==0]
        return (a[:,None]>b[None,:]).sum()+.5*(a[:,None]==b[None,:]).sum(),len(a)*len(b)
    rows=[]; jk=[]
    for mn in SPECS:
        g=own(L[L.model==mn]); parts={}
        for s,h in g.groupby('state'):
            if 0<h.y.sum()<len(h): parts[s]=(*auc_parts(h),len(h),int(h.y.sum()))
        W=sum(v[1] for v in parts.values())
        for s,v in parts.items(): rows.append(dict(model=mn,state=s,eligible=v[2],positives=v[3],pairs=v[1],pair_weight=v[1]/W,AUC=v[0]/v[1]))
        for s in parts: jk.append(dict(model=mn,left_out=s,pooled_AUC=sum(v[0] for k,v in parts.items() if k!=s)/(W-parts[s][1])))
    save(pd.DataFrame(rows),'within_by_state'); save(pd.DataFrame(jk),'within_jackknife')

    # G. label and design sensitivities, LOSO
    sp={k:SPECS[k] for k in ['Early growth','Baseline density','Neighbour density','LR compact (6)','LR full (14)','Random forest (14)']}
    def rel(parts):
        med=lambda c: x[c]-x.groupby('state')[c].transform('median')
        gr=med('g'); l0=np.log(x.d0); l1=np.log(x.d1)
        r0=l0-l0.groupby(x.state).transform('median'); r1=l1-l1.groupby(x.state).transform('median')
        def fn(z,tr):
            c1=gr>=gr.iloc[tr].quantile(.8)
            if parts=='growth': c2=x.d0<x.d0.iloc[tr].quantile(.8); c3=x.d1>=x.d1.iloc[tr].quantile(.5)
            else: c2=r0<r0.iloc[tr].quantile(.8); c3=r1>=r1.iloc[tr].quantile(.5)
            return (c1&c2&c3).astype(int).values,c2.values
        return fn
    tg=x.copy(); old10=x.censuscode.between(532,541); tg.loc[old10,'state']='Telangana'
    print('Telangana districts',x.district[old10].tolist())
    nonet={k:(v if v[0]=='rank' or k=='LR density only' else (v[0],[c for c in v[1] if c!='internet'])) for k,v in sp.items()}
    rows=[]
    for name,kw in [('growth relative to state median',dict(labfn=rel('growth'))),('all three conditions state-relative',dict(labfn=rel('all'))),('Telangana as separate state',dict(xx=tg)),('internet households dropped',dict(specs=nonet))]:
        kw.setdefault('specs',sp); r=own(run_units('loso',rf_jobs=2,**kw))
        for mn,g in r.groupby('model',sort=False):
            b=boot_ap(g) if name!='Telangana as separate state' else np.full(2,np.nan)
            ee=r[r.model=='Early growth']
            db=boot_ap(g)-boot_ap(ee) if name!='Telangana as separate state' else np.full(2,np.nan)
            if name=='Telangana as separate state':
                st=sorted(g.state.unique()); dr=states_boot(len(st),2000)
                def bt(h): gi=[np.flatnonzero(h.state.values==k) for k in st]; return np.array([ap(h.y.values[ix],h.score.values[ix]) for ix in (np.concatenate([gi[j] for j in row]) for row in dr)])
                b=bt(g); db=b-bt(ee)
            m=metrics(g.y,g.score,g.p)
            wp=[auc_parts(h) for _,h in g.groupby('state') if 0<h.y.sum()<len(h)]
            rows.append(dict(variant=name,model=mn,n=m['n'],pos=m['pos'],pos_states=int((g.groupby('state').y.sum()>0).sum()),prev=m['prev'],AP=m['PR-AUC'],AP_lo=q(b)[0],AP_hi=q(b)[1],dAP_early=m['PR-AUC']-ap(ee.y.values,ee.score.values),d_lo=q(db)[0],d_hi=q(db)[1],within_AUC=sum(a for a,_ in wp)/sum(b_ for _,b_ in wp)))
        if name.startswith('Telangana'): print(r[r.model=='LR full (14)'].groupby('state').y.sum().loc[['Andhra Pradesh','Telangana']])
    save(pd.DataFrame(rows),'sens_revision')

    # H. calibration slope and intercept with state-cluster intervals
    def cal(y,p):
        if y.min()==y.max(): return (np.nan,np.nan)   # resample with one class: skipped
        lp=np.log(np.clip(p,1e-6,1-1e-6)/(1-np.clip(p,1e-6,1-1e-6)))
        slope=LogisticRegression(C=1e8,max_iter=5000).fit(lp[:,None],y).coef_[0,0]
        a=0.
        for _ in range(60):
            pr=1/(1+np.exp(-(a+lp))); a+=np.clip((y-pr).sum()/max((pr*(1-pr)).sum(),1e-9),-1,1)
        return slope,a
    rows=[]
    for s in ['random','loso']:
        g=own(R[s][R[s].model=='LR full (14)']); gi=by_state_index(g); y=g.y.values; p=g.p.values
        v=np.array([cal(y[ix],p[ix]) for ix in (np.concatenate([gi[j] for j in row]) for row in DRAWS[:1000])])
        o=cal(y,p); rows.append(dict(scheme=s+(' (seed 42)' if s=='random' else ''),slope=o[0],draws_used=int(np.isfinite(v[:,0]).sum()),slope_lo=q(v[:,0])[0],slope_hi=q(v[:,0])[1],intercept=o[1],int_lo=q(v[:,1])[0],int_hi=q(v[:,1])[1]))
    save(pd.DataFrame(rows),'calibration')

    # I. what the label measures: g = ln(1 + later flow / early flow)
    early=d.total_2122+d.total_2223; late=d.total_2324+d.total_2425+d.total_2526
    assert np.allclose(x.g,np.log1p(late/early))
    t=d.assign(early=early,late=late).groupby('state')[['total_2122','total_2223','total_2324','total_2425','total_2526','early','late']].sum()
    t.loc['All matched districts']=t.sum(); t['late_over_early']=t.late/t.early
    save(t.loc[['Assam','Orissa','Andhra Pradesh','All matched districts']].reset_index(),'state_flows')
    print('done',time.time()-T0)

if __name__=='__main__': main()
