#!/usr/bin/env python
# coding: utf-8

# # 41B: Persistence and emergence in Indian district MSME registrations
# Generated from `src/` by `make_notebook.py`; run from the repository root. Seed 42. Raw files are in `data/raw/` (see `src/00_download.py`).

# In[1]:


import time, subprocess, sys
from pathlib import Path
from IPython.display import display, Image
PROJECT=Path.cwd(); START=time.time()
assert (PROJECT/'data/raw/RSQ_2479_10082026.pdf').exists()
for p in ['data/derived','outputs/tables','outputs/figures']: (PROJECT/p).mkdir(parents=True,exist_ok=True)


# ## Parse the annexure and run integrity checks

# In[2]:


import pdfplumber, pandas as pd, re, sys
from pathlib import Path
ROOT=PROJECT; RAW=ROOT/'data/raw'; DER=ROOT/'data/derived'
STATES=["Andaman And Nicobar Islands","Andhra Pradesh","Arunachal Pradesh","Assam","Bihar","Chandigarh","Chhattisgarh",
"Delhi","Goa","Gujarat","Haryana","Himachal Pradesh","Jammu And Kashmir","Jharkhand","Karnataka","Kerala","Ladakh",
"Lakshadweep","Madhya Pradesh","Maharashtra","Manipur","Meghalaya","Mizoram","Nagaland","Odisha","Puducherry","Punjab",
"Rajasthan","Sikkim","Tamil Nadu","Telangana","The Dadra And Nagar Haveli And Daman And Diu","Tripura","Uttar Pradesh",
"Uttarakhand","West Bengal"]
key=lambda s:re.sub('[^a-z]','',s.lower().replace('&','and'))
num=lambda x:0 if x in ('-','') else int(re.sub(r'[,\s]','',x))
years=[]; rows=[]; totals={}; fy=None
with pdfplumber.open(RAW/'RSQ_2479_10082026.pdf') as pdf:
    for pg,page in enumerate(pdf.pages):
        head=page.extract_text() or ''
        m=re.search(r'MSMEs Detail on Udyam\s+(?:for|For)\s+(?:the Year |FY )(\d{4}-\d\d)',head)
        if m: fy=m.group(1)
        for t in page.extract_tables():
            for r in t:
                if len(r)!=10: continue
                r=[(c or '').strip() for c in r]
                if any('total' in c.lower() for c in r[:3]) and r[6][:1].isdigit():
                    totals[fy]=[num(c) for c in r[3:]]; continue
                sl,st,d=r[0],r[1],r[2]
                if sl.isdigit() and r[6]:
                    rows.append(dict(fy=fy,sl=int(sl),stfrag=st,district=' '.join(d.split()),
                      **dict(zip(['micro','small','medium','total','mfg','services','trading'],map(num,r[3:])))))
                elif not sl.startswith('Sl') and (st or d) and not r[6] and 'Referred' not in sl and 'State' not in sl and rows:
                    # wrapped text spilling across a page break
                    if st: rows[-1]['stfrag']+=' '+st
                    if d and d!='District': rows[-1]['district']+=' '+' '.join(d.split())
df=pd.DataFrame(rows)
out=[]
for fy,g in df.groupby('fy',sort=True):
    g=g.reset_index(drop=True)
    assert list(g.sl)==list(range(1,len(g)+1)),(fy,[a for a,b in zip(g.sl,range(1,len(g)+1)) if a!=b][:5],len(g))
    # assign state: consume fragment stream against the known state names
    state=[None]*len(g); buf=''; start=None; cur=None
    for i,f in enumerate(g.stfrag):
        k=key(f)
        if not k: state[i]=cur; continue
        if start is None: start=i; buf=''
        buf+=k
        hit=[s for s in STATES if key(s)==buf]
        if hit:
            cur=hit[0]
            for j in range(start,i+1): state[j]=cur
            start=None
        elif not any(key(s).startswith(buf) for s in STATES): sys.exit(f'bad state fragment {fy} row {i} {buf!r} {f!r}')
        else: state[i]=None
    assert start is None,(fy,buf)
    g['state']=state; g['state']=g.state.bfill(); out.append(g.drop(columns='stfrag'))
df=pd.concat(out,ignore_index=True)
bad=df[(df[['micro','small','medium']].sum(axis=1)!=df.total)|(df[['mfg','services','trading']].sum(axis=1)!=df.total)]
print('rows per FY',df.fy.value_counts().sort_index().to_dict())
print('rows failing size-sum',(df[['micro','small','medium']].sum(axis=1)!=df.total).sum(),'sector-sum',(df[['mfg','services','trading']].sum(axis=1)!=df.total).sum())
cols=['micro','small','medium','total','mfg','services','trading']
for fy,g in df.groupby('fy'):
    print(fy,'sum',g[cols].sum().tolist()); print(fy,'pdf',totals.get(fy))
assert len(totals)==5, sorted(totals)
for fy,g in df.groupby('fy'): assert g[cols].sum().tolist()==totals[fy],(fy,totals[fy])
print('column sums equal printed totals for all', len(totals), 'years')
df.to_csv(DER/'udyam_district_fy.csv',index=False)


# ## Crosswalk to Census-2011 districts and build the panel

# In[3]:


import pandas as pd, numpy as np, re, shapefile
from shapely.geometry import shape
from shapely.strtree import STRtree
from pathlib import Path
ROOT=PROJECT; RAW=ROOT/'data/raw'; DER=ROOT/'data/derived'
key=lambda s:re.sub('[^a-z]','',str(s).lower().replace('&','and'))
def block(text): return {a:b for a,b in (x.split('>') for x in text.split())}
M={
'andamanandnicobarislands':'nikobars>nicobars southandamans>southandaman',
'andhrapradesh':'allurisitharamaraju>visakhapatnam anakapalli>visakhapatnam ananthapur>anantapur annamayya>ysr bapatla>guntur chitoor>chittoor eluru>westgodavari kakinada>eastgodavari konaseema>eastgodavari markapuram>prakasam nandyal>kurnool ntr>krishna palnadu>guntur parvathipurammanyam>vizianagaram polavaram>eastgodavari spsrnellore>sripottisriramulunellore srisathyasai>anantapur tirupati>chittoor',
'arunachalpradesh':'bichom>westkameng kamle>lowersubansiri keyipanyor>lowersubansiri kradaadi>kurungkumey leparada>westsiang longding>tirap lowersiang>westsiang namsai>lohit pakkekessang>eastkameng shiyomi>westsiang siang>eastsiang',
'assam':'bajali>barpeta biswanath>sonitpur charaideo>sivasagar hojai>nagaon kamrupmetro>kamrupmetropolitan karbiangelong>karbianglong majuli>jorhat marigaon>morigaon southsalmaramancachar>dhubri tamulpur>baksa westkarbianglong>karbianglong',
'bihar':'purbichamparan>purbachamparan',
'chhattisgarh':'balod>durg bemetara>durg balodbazar>raipur gariaband>raipur balrampur>surguja surajpur>surguja dantewada>dakshinbastardantewada sukma>dakshinbastardantewada kondagaon>bastar kanker>uttarbastarkanker kabirdham>kabeerdham korea>koriya manendragarhchirimiribharatpur>koriya gaurellapendramarwahi>bilaspur mungeli>bilaspur sakti>janjgirchampa sarangarhbilaigarh>raigarh khairgarhchhuikhadangandai>rajnandgaon mohlamanpurambagarhchouki>rajnandgaon rajnandagaon>rajnandgaon',
'delhi':'shahdara>northeast southeast>south',
'gujarat':'arvalli>sabarkantha botad>ahmadabad chhotaudepur>vadodara dang>thedangs devbhoomidwarka>jamnagar girsomnath>junagadh mahisagar>panchmahals morbi>rajkot vavtharad>banaskantha',
'haryana':'charkidadri>bhiwani gurugram>gurgaon hansi>hisar nuh>mewat',
'jammuandkashmir':'bandipora>bandipore baramulla>baramula budgam>badgam poonch>punch shopian>shupiyan',
'ladakh':'kargil>kargil lehladakh>lehladakh',
'jharkhand':'eastsinghbhum>purbisinghbhum hazaribag>hazaribagh koderma>kodarma sahebganj>sahibganj seraikelakharsawan>saraikelakharsawan westsinghbhum>pashchimisinghbhum',
'karnataka':'ballari>bellary belagavi>belgaum bengalururural>bangalorerural bengaluruurban>bangalore chamarajnagar>chamarajanagar chikballapur>chikkaballapura chikkamagaluru>chikmagalur dakshinkannad>dakshinakannada davangere>davanagere kalaburagi>gulbarga mysuru>mysore shivamogga>shimoga tumakuru>tumkur uttarkannad>uttarakannada vijayanagar>bellary vijayapura>bijapur',
'kerala':'pathanamthipta>pathanamthitta','lakshadweep':'lakshadweepdistrict>lakshadweep',
'madhyapradesh':'agarmalwa>shajapur eastnimar>khandwaeastnimar khargone>khargonewestnimar maihar>satna mauganj>rewa narsinghpur>narsimhapur niwari>tikamgarh pandhurna>chhindwara',
'maharashtra':'ahmednagar>ahmadnagar beed>bid buldhana>buldana gondia>gondiya palghar>thane raigad>raigarh',
'manipur':'jiribam>imphaleast kakching>thoubal kamjong>ukhrul kangpokpi>senapati noney>tamenglong pherzawl>churachandpur tengnoupal>chandel',
'meghalaya':'easternwestkhasihills>westkhasihills eastjaintiahills>jaintiahills westjaintiahills>jaintiahills northgarohills>eastgarohills southwestgarohills>westgarohills southwestkhasihills>westkhasihills',
'mizoram':'hnahthial>lunglei khawzawl>champhai saitual>aizawl',
'nagaland':'chumoukedima>dimapur niuland>dimapur meluri>phek noklak>tuensang shamator>tuensang tseminyu>kohima kiphrie>kiphire',
'odisha':'angul>anugul boudh>baudh deogarh>debagarh jagatsinghpur>jagatsinghapur nabarangpur>nabarangapur sonepur>subarnapur',
'punjab':'fazilka>firozpur firozepur>firozpur malerkotla>sangrur pathankot>gurdaspur sasnagar>sahibzadaajitsinghnagar srimuktsarsahib>muktsar',
'rajasthan':'balotra>barmer beawar>ajmer chittorgarh>chittaurgarh deeg>bharatpur dholpur>dhaulpur didwanakuchaman>nagaur jalore>jalor jhunjhunu>jhunjhunun khairthaltijara>alwar kotputlibehror>jaipur phalodi>jodhpur salumbar>udaipur',
'sikkim':'gangtok>eastdistrict pakyong>eastdistrict gyalshing>westdistrict soreng>westdistrict mangan>northdistrict namchi>southdistrict',
'tamilnadu':'chengalpattu>kancheepuram kallakurichi>viluppuram kanchipuram>kancheepuram mayiladuthurai>nagapattinam ranipet>vellore tenkasi>tirunelveli thenilgirish>thenilgiris tirupathur>vellore tuticorin>thoothukkudi villupuram>viluppuram',
'tripura':'gomati>southtripura khowai>westtripura sepahijala>westtripura unakoti>northtripura',
'uttarakhand':'haridwar>hardwar paurigarhwal>garhwal',
'uttarpradesh':'ambedakarnagar>ambedkarnagar amethi>sultanpur amroha>jyotibaphulenagar ayodhya>faizabad bhadohi>santravidasnagarbhadohi bulandshahar>bulandshahr gorakhapur>gorakhpur hapur>ghaziabad hathras>mahamayanagar kasganj>kanshiramnagar lakhimpurkheri>kheri maharajganj>mahrajganj prayagraj>allahabad sambhal>moradabad santkabeernagar>santkabirnagar shamli>muzaffarnagar shravasti>shrawasti',
'westbengal':'alipurduar>jalpaiguri jhargram>paschimmedinipur kalimpong>darjiling paschimbardhaman>barddhaman purbabardhaman>barddhaman coochbehar>kochbihar darjeeling>darjiling eastmedinipur>purbamedinipur hooghly>hugli howrah>haora kolkota>kolkata malda>maldah northpraganas>northtwentyfourparganas southpraganas>southtwentyfourparganas westmedinipur>paschimmedinipur purulia>puruliya',
}
TEL={'adilabad':'adilabad komarambheemasifabad mancherial nirmal','nizamabad':'nizamabad kamareddy','karimnagar':'karimnagar jagitial peddapalli rajannasircilla',
'medak':'medak sangareddy siddipet','hyderabad':'hyderabad','rangareddy':'rangareddi medchalmalkajgiri vikarabad','mahbubnagar':'mahabubnagar jogulambagadwal nagarkurnool narayanpet wanaparthy',
'nalgonda':'nalgonda suryapet yadadribhuvanagiri','warangal':'warangal hanumakonda jangoan jayashankarbhupalapally mahabubabad mulugu','khammam':'khammam bhadradrikothagudem'}
# Pure renames/spellings (not boundary aggregation)
cen=pd.read_csv(RAW/'india-districts-census-2011.csv')
assert cen.Population.sum()==1210854977, 'Census total differs from official 2011 total'
cen['s']=cen['State name'].map(key).replace({'orissa':'odisha','pondicherry':'puducherry','nctofdelhi':'delhi'})
cen['k']=cen['District name'].map(key)
ckeys=set(zip(cen.s,cen.k))
def parent(state,k):
    s=key(state)
    if s=='telangana':
        for p,ch in TEL.items():
            if k in ch.split(): return ('andhrapradesh',p)
    if s=='ladakh': s='jammuandkashmir'
    mp=block(M.get(key(state),''))
    if s=='thedadraandnagarhavelianddamananddiu':
        s='dadraandnagarhaveli' if k=='dadraandnagarhaveli' else 'damananddiu'
    return (s,mp.get(k,k))
u=pd.read_csv(DER/'udyam_district_fy.csv'); u['k']=u.district.map(key)
u[['ps','pk']]=[parent(s,k) for s,k in zip(u.state,u.k)]
miss=sorted({(a,b) for a,b in zip(u.ps,u.pk)}-ckeys); assert not miss,miss
u[['state','district','fy','ps','pk','total','mfg']].rename(columns={'ps':'parent_state_key','pk':'parent_district_key'}).to_csv(DER/'crosswalk_applied.csv',index=False)
nchild=u[u.fy=='2025-26'].groupby(['ps','pk']).size()
w=u.pivot_table(index=['ps','pk'],columns='fy',values=['total','mfg','services','trading','micro'],aggfunc='sum')
w.columns=[f'{a}_{b[2:4]}{b[5:]}' for a,b in w.columns]
w['n_children']=nchild
c=cen.set_index(['s','k'])
print('Census districts without Udyam rows:',sorted(ckeys-set(w.index)))
w.index.names=['s','k']; d=w.join(c,how='inner').reset_index()
H=d.Households
f=pd.DataFrame(dict(censuscode=d['District code'],state=d['State name'].str.title(),district=d['District name'],n_children=d.n_children,population=d.Population,
 literacy=100*d.Literate/d.Population, female_literacy=100*d.Female_Literate/d.Female,
 urban_share=100*d.Urban_Households/(d.Urban_Households+d.Rural_Households),
 nonfarm_share=100*(d.Household_Workers+d.Other_Workers)/d.Workers, sc_share=100*d.SC/d.Population, st_share=100*d.ST/d.Population,
 electricity=100*d.Housholds_with_Electric_Lighting/H, clean_fuel=100*d.LPG_or_PNG_Households/H,
 latrine=100*d.Having_latrine_facility_within_the_premises_Total_Households/H, internet=100*d.Households_with_Internet/H))
for col in [c for c in d.columns if re.match(r'(total|mfg|trading|services|micro)_\d{4}$',c)]: f[col]=d[col]
# region (zonal grouping used for leave-one-region-out)
Z={'North':'Jammu And Kashmir,Himachal Pradesh,Punjab,Chandigarh,Uttarakhand,Haryana,Nct Of Delhi,Rajasthan',
'Central':'Uttar Pradesh,Chhattisgarh,Madhya Pradesh','East':'Bihar,West Bengal,Jharkhand,Orissa',
'Northeast':'Sikkim,Arunachal Pradesh,Nagaland,Manipur,Mizoram,Tripura,Meghalaya,Assam',
'West':'Daman And Diu,Dadra And Nagar Haveli,Maharashtra,Gujarat,Goa',
'South':'Andhra Pradesh,Karnataka,Lakshadweep,Kerala,Tamil Nadu,Pondicherry,Andaman And Nicobar Islands'}
zm={s:z for z,v in Z.items() for s in v.split(',')}; f['region']=f.state.map(zm); assert f.region.notna().all(),f[f.region.isna()].state.unique()
# queen contiguity on Census-2011 polygons
r=shapefile.Reader(str(RAW/'2011_Dist'))
codes=[int(x['censuscode']) for x in r.records()]; geoms=[shape(s.__geo_interface__).buffer(0) for s in r.shapes()]
tree=STRtree(geoms); edges=set()
for i,g in enumerate(geoms):
    for j in tree.query(g.buffer(0.005)):
        j=int(j)
        if i!=j and codes[i] in set(f.censuscode) and codes[j] in set(f.censuscode) and g.buffer(0.005).intersects(geoms[j]):
            edges.add(tuple(sorted((codes[i],codes[j]))))
pd.DataFrame(sorted(edges),columns=['a','b']).to_csv(DER/'district_edges.csv',index=False)
nm=dict(zip(codes,[x['DISTRICT'] for x in r.records()]))
bad=[(a,b,nm.get(a)) for a,b in zip(f.censuscode,f.district) if key(nm.get(a,''))[:3]!=key(b)[:3]]
print('polygon/census name prefix differences',len(bad),bad[:20]); print('no polygon',sorted(set(f.censuscode)-set(codes)))
f.to_csv(DER/'district_panel.csv',index=False)
deg=pd.Series([x for e in edges for x in e]).value_counts()
print('panel',len(f),'states',f.state.nunique(),'edges',len(edges),'isolates',len(set(f.censuscode)-set(deg.index)),'mean deg',deg.mean())
print('aggregated parents',(f.n_children>1).sum())
for y in ['2122','2223','2324','2425','2526']: print(y,'matched',f['total_'+y].sum(),'raw',u[u.fy==f'20{y[:2]}-{y[2:]}'].total.sum())


# ## Labels, features, models and validation (inner tuning is GroupKFold by state: see `fit`)

# In[4]:


import numpy as np, pandas as pd, warnings
from pathlib import Path
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, FunctionTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import GroupKFold, GridSearchCV, StratifiedKFold
from sklearn.metrics import average_precision_score, brier_score_loss
ROOT=PROJECT; SEED=42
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


# ## Main analysis, sensitivities, diagnostics

# In[5]:


import time, json, sys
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


# ## Post hoc diagnostics (added after seeing the transfer failure)

# In[6]:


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


# ## Revision analyses (repeated splits, intervals, permutation, power, sensitivities)

# In[7]:


import os
def script(f):
    r=subprocess.run([sys.executable,'src/'+f],cwd=PROJECT,env={**os.environ,'PYTHONPATH':str(PROJECT/'src'),'PYTHONWARNINGS':'ignore'},capture_output=True,text=True); print(r.stdout[-30000:]); print(r.stderr[-3000:]); assert r.returncode==0


# In[8]:


script('06_robust.py')


# ## Crosswalk checks and multi-parent sensitivity

# In[9]:


script('07_crosswalk.py')


# ## Concentration forecast (post hoc)

# In[10]:


script('08_volume.py')


# In[11]:


script('09_circularity.py')


# ## Figures

# In[12]:


script('05_figures.py')


# In[13]:


for f in sorted((PROJECT/'outputs/figures').glob('*.png')): print(f.name); display(Image(filename=str(f),width=520))


# ## Leakage unit tests

# In[14]:


r=subprocess.run([sys.executable,'-m','pytest','-q','tests','-p','no:cacheprovider'],cwd=PROJECT,capture_output=True,text=True); print(r.stdout[-1500:]); assert r.returncode==0


# In[15]:


print(f'Total runtime: {time.time()-START:.0f} s')

