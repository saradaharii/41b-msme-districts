"""Map current Udyam districts to Census-2011 parents and build the modelling panel."""
import pandas as pd, numpy as np, re, shapefile
from shapely.geometry import shape
from shapely.strtree import STRtree
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]; RAW=ROOT/'data/raw'; DER=ROOT/'data/derived'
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
