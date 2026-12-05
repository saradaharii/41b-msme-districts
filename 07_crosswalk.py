"""Crosswalk source checks and sensitivity of results to splitting multi-parent districts."""
import importlib.util, re, numpy as np, pandas as pd
from pathlib import Path
from core import *
OUT=ROOT/'outputs/tables'; DER=ROOT/'data/derived'
spec=importlib.util.spec_from_file_location('r6',ROOT/'src/06_robust.py'); r6=importlib.util.module_from_spec(spec); spec.loader.exec_module(r6)
key=lambda s:re.sub('[^a-z]','',str(s).lower().replace('&','and'))
cw=pd.read_csv(DER/'crosswalk_applied.csv'); cw['k']=cw.district.map(key); cw['s']=cw.state.map(key)
src=pd.read_csv(ROOT/'data/crosswalk_sources.csv')
base=cw[cw.fy=='2025-26'][['state','district','s','k','parent_state_key','parent_district_key']]
m=base.merge(src,on=['s','k'],how='left')
assert m.source_type.notna().sum()==len(src),'a checked district did not match the annexure'
chk=m[m.source_type.notna()]
chk_ok=[r.parent_district_key in r.parents_in_source.split('|') for r in chk.itertuples()]
m['assigned_parent_in_source']=pd.Series(chk_ok,index=chk.index,dtype=object)
renamed=(m.k!=m.parent_district_key)|(m.s!=m.parent_state_key)
m['confidence']=np.select([m.source_type.eq('official'),m.source_type.eq('secondary'),~renamed],['checked: government page','checked: secondary page','name identical to Census 2011 district'],'assigned by author-written mapping, not independently checked')
m.drop(columns=['s','k']).to_csv(DER/'crosswalk.csv',index=False)
summ=dict(annexure_districts=len(m),name_differs_or_state_changes=int(renamed.sum()),checked_government=int(m.source_type.eq('official').sum()),checked_secondary=int(m.source_type.eq('secondary').sum()),
 agree=int(sum(chk_ok)),checked=len(chk),multi_parent_found=int(chk.parents_in_source.str.contains(r'\|').sum()),unchecked_renamed=int((renamed&m.source_type.isna()).sum()))
pd.DataFrame([summ]).to_csv(OUT/'crosswalk_check.csv',index=False); print(summ)

d,A=load(); cen=pd.read_csv(ROOT/'data/raw/india-districts-census-2011.csv')
cen['s']=cen['State name'].map(key).replace({'orissa':'odisha','pondicherry':'puducherry','nctofdelhi':'delhi'}); cen['k']=cen['District name'].map(key)
code=dict(zip(zip(cen.s,cen.k),cen['District code'])); pop=dict(zip(cen['District code'],cen.Population)); row={c:i for i,c in enumerate(d.censuscode)}
cols=[c for c in d.columns if re.match(r'(total|mfg|trading|services|micro)_\d{4}$',c)]
u=pd.read_csv(DER/'udyam_district_fy.csv'); u['s']=u.state.map(key); u['k']=u.district.map(key)
multi=chk[chk.parents_in_source.str.contains(r'\|')]
def variant(mode):
    z=d.copy(); z[cols]=z[cols].astype(float)
    for r in multi.itertuples():
        ps=r.parent_state_key; codes=[code[(ps,p)] for p in r.parents_in_source.split('|')]
        w=np.array([pop[c] for c in codes],float)
        if mode=='population share': w/=w.sum()
        else: w=np.array([c!=code[(ps,r.parent_district_key)] for c in codes],float); w/=w.sum()
        for t in u[u.state.eq(r.state)&u.district.eq(r.district)].itertuples():
            y=t.fy[2:4]+t.fy[5:]
            for col in ['total','mfg','trading','services','micro']:
                v=getattr(t,col); name=f'{col}_{y}'
                z.loc[row[code[(ps,r.parent_district_key)]],name]-=v
                for c,wi in zip(codes,w): z.loc[row[c],name]+=wi*v
    assert np.allclose(z[cols].sum(),d[cols].sum()) and (z[cols]>-1e-6).all().all()
    return z
x0=build(d); y0,e0=r6.YF,r6.ELF
sp={k:SPECS[k] for k in ['Early growth','Baseline density','Neighbour density','LR compact (6)','LR full (14)','Random forest (14)']}
rows=[]
for mode in ['population share','all to the other parent(s)']:
    x=build(variant(mode)); y,el,_,_=labels(x,np.arange(len(x)))
    changed=int(((y!=y0)&(el|e0)).sum())
    r=r6.own(r6.run_units('loso',xx=x,specs=sp,rf_jobs=2))
    ee=r[r.model=='Early growth']
    for mn,g in r.groupby('model',sort=False):
        db=r6.boot_ap(g)-r6.boot_ap(ee); w=[]
        for _,h in g.groupby('state'):
            a=h.score.values[h.y.values==1]; b=h.score.values[h.y.values==0]
            if len(a) and len(b): w.append(((a[:,None]>b[None,:]).sum()+.5*(a[:,None]==b[None,:]).sum(),len(a)*len(b)))
        met=metrics(g.y,g.score,g.p)
        rows.append(dict(variant=mode,model=mn,labels_changed=changed,n=met['n'],pos=met['pos'],prev=met['prev'],AP=met['PR-AUC'],dAP_early=met['PR-AUC']-r6.ap(ee.y.values,ee.score.values),d_lo=r6.q(db)[0],d_hi=r6.q(db)[1],within_AUC=sum(a for a,_ in w)/sum(b for _,b in w)))
t=pd.DataFrame(rows); t.to_csv(OUT/'sens_crosswalk.csv',index=False); print(t.round(3).to_string(index=False))
