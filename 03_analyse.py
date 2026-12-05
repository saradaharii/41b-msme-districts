import time, json, sys
from core import *
T=time.time(); OUT=ROOT/'outputs/tables'
d,A=load(); x=build(d); idx=np.arange(len(x))
def save(df,name): df.to_csv(OUT/f'{name}.csv',index=False); print(f'\n## {name}\n',df.round(3).to_string(index=False),flush=True)

# 1 audit / EDA / target conditions
y,el,th,(c1,c2,c3)=labels(x,idx)
print('thresholds',{k:round(v,4) for k,v in th.items()},'min s0',x.s0.min())
save(pd.DataFrame([('C1 growth >= P80',c1.sum()),('C2 non-incumbent D0 < P80',c2.sum()),('C3 D1 >= median',c3.sum()),('C1 and C2',(c1&c2).sum()),('C1 and C3',(c1&c3).sum()),('C2 and C3',(c2&c3).sum()),('All three (y=1)',y.sum())],columns=['condition','districts']),'conditions')
x['y_full']=y
save(x.groupby('state').agg(districts=('y_full','size'),positives=('y_full','sum'),median_d0=('d0','median'),median_g=('g','median')).reset_index(),'by_state')
save(x[['d0','d1','g','early_growth','mfg_share']+CENSUS].describe().T.reset_index().assign(missing=lambda t:[int(x[c].isna().sum()) for c in t['index']]),'eda')

# 2 main validation
res={}; coefs=[]
for sc in ['random','loso','loro','buf1','buf2']:
    res[sc]=run(x,A,sc,keep=coefs if sc=='loso' else None); res[sc].to_csv(OUT/f'oof_{sc}.csv',index=False)
    print(sc,'done',round(time.time()-T),flush=True)
main=pd.concat([summarise(r).assign(scheme=s) for s,r in res.items()]); save(main,'main_results')
rows=[]
for s,r in res.items():
    for m in ['Early growth','LR density only','LR compact (6)','LR full (14)','Random forest (14)']:
        c=cluster_boot(r,m); rows.append(dict(scheme=s,model=m,P_lo=c['P@10%'][0],P_hi=c['P@10%'][1],AP_lo=c['PR-AUC'][0],AP_hi=c['PR-AUC'][1]))
save(pd.DataFrame(rows),'cis')
rows=[]
for s,r in res.items():
    for a in ['LR compact (6)','LR full (14)']:
        for b in ['Early growth','Neighbour density','LR density only']:
            c=cluster_boot(r,a,b); ma=summarise(r).set_index('model')
            rows.append(dict(scheme=s,model=a,baseline=b,dP=ma.loc[a,'P@10%']-ma.loc[b,'P@10%'],dP_lo=c['P@10%'][0],dP_hi=c['P@10%'][1],dAP=ma.loc[a,'PR-AUC']-ma.loc[b,'PR-AUC'],dAP_lo=c['PR-AUC'][0],dAP_hi=c['PR-AUC'][1]))
save(pd.DataFrame(rows),'paired')
# random split repeated over seeds
rr=[summarise(run(x,A,'random',specs={k:SPECS[k] for k in ['Early growth','LR compact (6)','LR full (14)']},seed=s)).assign(seed=s) for s in range(20)]
rr=pd.concat(rr); save(rr.groupby('model')[['pos','P@10%','PR-AUC','Brier']].agg(['mean','std']).pipe(lambda t:t.set_axis(['_'.join(c) for c in t.columns],axis=1)).reset_index(),'random_20seeds')
# per fold counts
for s in ['loso','loro','random','buf1','buf2']:
    g=res[s][res[s].model=='LR full (14)']
    t=g.groupby('fold').agg(test_eligible=('y','size'),test_pos=('y','sum'),train_eligible=('n_train','first'),train_pos=('pos_train','first'),C=('C','first')).reset_index()
    t['mean_p']=g.groupby('fold').p.mean().values; save(t,f'folds_{s}')

# 3 leakage-controlled vs full-sample labels
g=res['loso'][res['loso'].model=='LR full (14)']
yf=y[g.i]; j=((yf==1)&(g.y==1)).sum()/((yf==1)|(g.y==1)).sum()
cmp=[dict(labels='training-fold thresholds',**metrics(g.y,g.score)),dict(labels='full-sample thresholds (same scores)',**metrics(yf,g.score))]
save(pd.DataFrame(cmp).assign(jaccard=j,full_pos_all=y.sum(),fold_pos=g.y.sum()),'label_leakage')

# 4 sensitivities (all LOSO)
sp={k:SPECS[k] for k in ['Early growth','Neighbour density','LR compact (6)','LR full (14)']}
def sens(name,xx=x,AA=A,specs=sp,**kw): return summarise(run(xx,AA,'loso',specs=specs,**kw)).assign(variant=name)
rows=[]
for gq in [.75,.80,.85]:
    for fq in [.40,.50,.60]: rows.append(sens(f'g{int(gq*100)}_f{int(fq*100)}',gq=gq,fq=fq))
save(pd.concat(rows),'sens_threshold')
ud=x.n_children.values==1; nine=x.state.isin(NINE).values
def sub(mask): return x[mask].reset_index(drop=True),A[np.ix_(mask,mask)]
V=[sens('main'),sens('manufacturing-only target',build(d,sector='mfg')),sens('baseline 31 Mar 2024',build(d,t0=2024)),
   sens('early feature = FY23 inflow per 1000',build(d,window='level')),sens('epsilon = 0.001',build(d,eps=1e-3)),
   sens('balanced class weights',weight='balanced'),sens('unaggregated districts only',*sub(ud)),sens('nine V2 candidate states',*sub(nine))]
save(pd.concat(V),'sens_other')
for nm,xx in [('mfg',build(d,sector='mfg')),('t0_2024',build(d,t0=2024)),('eps',build(d,eps=1e-3))]:
    yy=labels(xx,idx)[0]; print(nm,'positives',yy.sum(),'overlap with main',int((yy&y).sum()),'jaccard',round((yy&y).sum()/(yy|y).sum(),3))
ab={'Udyam: density, early growth, mfg':('lr',['log_d0','early_growth','mfg_share']),'+ neighbour density':('lr',['log_d0','early_growth','mfg_share','log_nbr']),'Census only':('lr',CENSUS),'All 14':('lr',FULL),'All 14 minus neighbour':('lr',[f for f in FULL if f!='log_nbr'])}
save(summarise(run(x,A,'loso',specs=ab)),'ablation')

# 5 spatial diagnostics
def W_of(ix): 
    W=A[np.ix_(ix,ix)].astype(float); s=W.sum(1,keepdims=True); return np.divide(W,s,out=np.zeros_like(W),where=s>0)
rows=[('label (full-sample), all districts',*morans_i(y,W_of(idx)))]
for s in ['loso','buf1','random']:
    for m in ['LR compact (6)','LR full (14)']:
        g=res[s][res[s].model==m].sort_values('i'); rows.append((f'OOF residual {s} {m}',*morans_i(g.y-g.p,W_of(g.i.values))))
save(pd.DataFrame(rows,columns=['series','morans_I','perm_p']),'morans')
g=res['loso'][res['loso'].model=='LR full (14)']
border=np.array([bool((x.state.values[np.where(A[i])[0]]!=x.state.values[i]).any()) for i in g.i])
save(pd.DataFrame([dict(group=n,**metrics(g.y[m],g.score[m],g.p[m])) for n,m in [('border',border),('interior',~border)]]),'border')

# 6 coefficients (refit on all eligible, state-cluster bootstrap)
x['log_nbr']=lag(x,A); xe=x[el].reset_index(drop=True); ye=y[el]; cf=pd.DataFrame(coefs)
for mn,f in [('LR full (14)',FULL),('LR compact (6)',COMPACT)]:
    m,C=fit(xe[f],ye,xe.state,'lr'); beta=m.named_steps['m'].coef_[0]
    rng=np.random.default_rng(SEED); gr=list(xe.groupby('state').indices.values()); bs=[]
    for _ in range(1000):
        ix=np.concatenate([gr[j] for j in rng.integers(0,len(gr),len(gr))])
        if ye[ix].sum()<2: continue
        bs.append(make_lr().set_params(m__C=C).fit(xe[f].iloc[ix],ye[ix]).named_steps['m'].coef_[0])
    q=np.percentile(bs,[2.5,97.5],axis=0); z=cf[cf.model==mn]
    t=pd.DataFrame(dict(feature=f,coef=beta,lo=q[0],hi=q[1],fold_mean=z[f].mean().values,fold_sd=z[f].std().values,same_sign=[(np.sign(z[ff])==np.sign(b)).mean() for ff,b in zip(f,beta)],C=C,EPV=ye.sum()/len(f)))
    save(t,'coef_'+('full' if len(f)==14 else 'compact'))
C_ = xe[FULL].corr().abs(); np.fill_diagonal(C_.values,0) if C_.values.flags.writeable else None
cc=xe[FULL].corr(); vif=np.diag(np.linalg.inv(cc.values)); save(pd.DataFrame(dict(feature=FULL,VIF=vif)),'vif')

# 7 subgroups, errors, watchlist
x['scale']=pd.qcut(x.groupby('state').s0.transform('sum'),3,labels=['small','mid','large']).astype(str)
x['urban']=np.where(x.urban_share>=x.urban_share.median(),'more urban','more rural'); print('urban cut',x.urban_share.median())
rows=[]
for mn in ['Early growth','LR compact (6)','LR full (14)']:
    g=res['loso'][res['loso'].model==mn]
    for dim in ['region','scale','urban']:
        for lv,h in g.groupby(x[dim].values[g.i]):
            if h.y.sum()>0: rows.append(dict(model=mn,dim=dim,level=lv,**metrics(h.y,h.score)))
save(pd.DataFrame(rows),'subgroups')
g=res['loso'][res['loso'].model=='LR full (14)'].sort_values('p',ascending=False).reset_index(drop=True); g['rank']=g.index+1
why=[]
for _,r in g.iterrows():
    _,_,tr,te,h=(None,None,*next((tr,te,h) for n,tr,te,h in folds(x,A,'loso') if n==r.state)) if _<25 else (None,None,None,None,None)
    if tr is None: why.append(''); continue
    yy,elg,_,_=labels(x,tr); xx=x.copy(); xx['log_nbr']=lag(x,A); xx.loc[tr,'log_nbr']=lag(x,A,h)[tr]; tre=tr[elg[tr]]
    m,_=fit(xx[FULL].iloc[tre],yy[tre],x.state.values[tre],'lr')
    z=m[:-1].transform(xx[FULL].iloc[[r.i]])[0]*m.named_steps['m'].coef_[0]; o=np.argsort(-z)[:3]
    why.append('; '.join(f'{FULL[k]} {z[k]:+.2f}' for k in o))
g['top_contributions']=why
for c in ['d0','d1','g','early_growth']: g[c]=x[c].values[g.i]
g.to_csv(OUT/'ranking_loso_full.csv',index=False)
save(g.head(20)[['rank','district','state','p','y','d0','d1','g','top_contributions']],'watchlist')
save(g[g.y==0].head(8)[['rank','district','state','p','d0','d1','g','early_growth']],'false_pos')
save(g[g.y==1].tail(8)[['rank','district','state','p','d0','d1','g','early_growth']],'false_neg')
k=int(round(.1*len(g))); print('top10pct k',k,'hits',g.y[:k].sum(),'of',g.y.sum())
# per-state descriptive worked example
rows=[]
for st,h in g.groupby('state'):
    if len(h)>=25: rows.append(dict(state=st,eligible=len(h),positives=h.y.sum(),hits_top5=h.nlargest(5,'p').y.sum(),hits_top5_early=res['loso'].query("model=='Early growth' and state==@st").nlargest(5,'score').y.sum(),expected_random=5*h.y.mean()))
save(pd.DataFrame(rows),'state_top5')
x.to_csv(ROOT/'data/derived/district_model_table.csv',index=False)
print('runtime_s',round(time.time()-T))
