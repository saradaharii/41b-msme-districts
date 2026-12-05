"""Post hoc diagnostics added after seeing the leave-state-out failure (flagged as such in the paper)."""
from core import *
OUT=ROOT/'outputs/tables'; d,A=load(); x=build(d); y,el,th,_=labels(x,np.arange(len(x)))
def within(g):
    num=den=hit=pos=exp=0
    for _,h in g.groupby('state'):
        P=int(h.y.sum()); N=len(h)-P
        if P==0 or N==0: continue
        s=h.score.values; a=s[h.y.values==1]; b=s[h.y.values==0]
        num+=(a[:,None]>b[None,:]).sum()+.5*(a[:,None]==b[None,:]).sum(); den+=P*N
        hit+=h.nlargest(P,'score').y.sum(); pos+=P; exp+=P*P/len(h)
    return num/den if den else np.nan, hit, pos, exp, den
rng=np.random.default_rng(SEED); rows=[]
for sc in ['loso','buf1','buf2']:
    r=pd.read_csv(OUT/f'oof_{sc}.csv')
    for m,g in r.groupby('model',sort=False):
        auc,hit,pos,exp,den=within(g)
        parts=[h for _,h in g.groupby('state') if 0<h.y.sum()<len(h)]
        bs=[]
        for k in range(2000):
            ix=rng.integers(0,len(parts),len(parts))  # 2000 draws keep the random stream; first 1000 are used
            if k<1000: bs.append(within(pd.concat([parts[j].assign(state=f'{n}') for n,j in enumerate(ix)]))[0])
        rows.append(dict(scheme=sc,model=m,states_used=len(parts),within_state_AUC=auc,lo=np.percentile(bs,2.5),hi=np.percentile(bs,97.5),hits_at_state_npos=int(hit),positives=int(pos),expected_random=exp))
    print(sc,flush=True)
t=pd.DataFrame(rows); t.to_csv(OUT/'within_state.csv',index=False); print(t.round(3).to_string(index=False))
# optimism: random minus LOSO, paired on districts eligible in both, state-cluster bootstrap
a=pd.read_csv(OUT/'oof_random.csv'); b=pd.read_csv(OUT/'oof_loso.csv'); rows=[]
for m in ['LR compact (6)','LR full (14)','Random forest (14)','Early growth']:
    j=a[a.model==m].merge(b[b.model==m],on=['i','state'],suffixes=('_r','_l'))
    gr=list(j.groupby('state').indices.values()); f=lambda ix: average_precision_score(j.y_r.values[ix],j.score_r.values[ix])-average_precision_score(j.y_l.values[ix],j.score_l.values[ix])
    bs=[f(np.concatenate([gr[k] for k in rng.integers(0,len(gr),len(gr))])) for _ in range(2000)]
    rows.append(dict(model=m,n=len(j),dAP=f(np.arange(len(j))),lo=np.nanpercentile(bs,2.5),hi=np.nanpercentile(bs,97.5)))
t=pd.DataFrame(rows); t.to_csv(OUT/'optimism.csv',index=False); print(t.round(3).to_string(index=False))
# share of variance in growth between states
m=x.groupby('state').g.transform('mean'); print('R2 state dummies on g',round(1-((x.g-m)**2).sum()/((x.g-x.g.mean())**2).sum(),3))
x['y']=y; top=x.groupby('state').y.sum().sort_values(ascending=False).head(3); print(top,top.sum()/y.sum())
