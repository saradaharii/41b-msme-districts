"""Parse the Lok Sabha USQ 2479 annexure into a district x FY table, with integrity checks."""
import pdfplumber, pandas as pd, re, sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]; RAW=ROOT/'data/raw'; DER=ROOT/'data/derived'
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
