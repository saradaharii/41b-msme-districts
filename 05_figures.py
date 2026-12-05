import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt, shapefile
from matplotlib.collections import PatchCollection
from matplotlib.patches import Polygon
from sklearn.metrics import precision_recall_curve
from core import *
OUT=ROOT/'outputs/tables'; F=ROOT/'outputs/figures'
plt.rcParams.update({'font.family':'DejaVu Serif','font.size':7.5,'axes.spines.top':False,'axes.spines.right':False,'savefig.dpi':400})
R={s:pd.read_csv(OUT/f'oof_{s}.csv') for s in ['random','loso','loro','buf1','buf2']}
M=['Early growth','LR compact (6)','LR full (14)','Random forest (14)']; C=['#777777','#E69F00','#0072B2','#009E73']; ls=[':','--','-','-.']
fig,ax=plt.subplots(1,2,figsize=(3.45,1.9),sharey=True)
for a,s,t in zip(ax,['random','loso'],['(a) Random 5-fold','(b) Leave-one-state-out']):
    for m,c,l in zip(M,C,ls):
        g=R[s][R[s].model==m]; p,r,_=precision_recall_curve(g.y,g.score); a.plot(r,p,color=c,ls=l,lw=1.1,label=m)
    a.axhline(g.y.mean(),color='k',lw=.6); a.set_title(t,fontsize=7.5); a.set_xlabel('Recall'); a.set_ylim(0,1)
ax[0].set_ylabel('Precision'); fig.legend(*ax[0].get_legend_handles_labels(),loc='lower center',ncol=2,fontsize=6.5,frameon=False,bbox_to_anchor=(.55,-.13))
fig.tight_layout(); fig.savefig(F/'fig_pr.png',bbox_inches='tight'); plt.close()
main=pd.read_csv(OUT/'main_results.csv'); ci=pd.read_csv(OUT/'cis.csv'); S=['random','loso','loro','buf1','buf2']
r100=pd.read_csv(OUT/'random100.csv').query("labels=='fold'").set_index('model')
fig,a=plt.subplots(figsize=(3.45,2.1))
for k,(m,c) in enumerate(zip(M,C)):
    v=main[main.model==m].set_index('scheme').loc[S,'PR-AUC'].values.copy(); q=ci[ci.model==m].set_index('scheme').loc[S]
    lo=q.AP_lo.values.copy(); hi=q.AP_hi.values.copy()
    v[0]=r100.loc[m,'PR-AUC']; lo[0]=r100.loc[m,'AP_state_lo']; hi[0]=r100.loc[m,'AP_state_hi']
    xs=np.arange(5)+(k-1.5)*.2; a.bar(xs,v,.19,color=c,label=m); a.vlines(xs,lo,hi,color='k',lw=.7)
a.axhline(.073,color='k',lw=.6,ls='--'); a.set_xticks(range(5),['Random\n(100 splits)','State','Region','Buffer 1','Buffer 2']); a.set_ylabel('Pooled PR-AUC (0 to 1)'); a.legend(fontsize=6,frameon=False)
fig.tight_layout(); fig.savefig(F/'fig_schemes.png'); plt.close()
t=pd.read_csv(OUT/'coef_full.csv')
names={'log_d0':'Baseline density (log)','early_growth':'Early growth','mfg_share':'Manufacturing share','log_nbr':'Neighbour density (log)','literacy':'Literacy','urban_share':'Urban households','nonfarm_share':'Non-farm workers','sc_share':'SC share','st_share':'ST share','log_pop':'Population (log)','electricity':'Electric lighting','clean_fuel':'LPG/PNG fuel','latrine':'Latrine on premises','internet':'Internet households'}
fig,a=plt.subplots(figsize=(3.45,2.5)); y=np.arange(len(t))[::-1]
a.hlines(y,t.lo,t.hi,color='#0072B2',lw=1.2); a.plot(t.coef,y,'o',color='#0072B2',ms=3.5); a.axvline(0,color='k',lw=.6)
a.set_yticks(y,[names[f] for f in t.feature]); a.set_xlabel('Standardised log-odds (95% interval)')
fig.tight_layout(); fig.savefig(F/'fig_coef.png'); plt.close()
fig,a=plt.subplots(figsize=(3.45,2.3))
a.plot([0,.6],[0,.6],'k',lw=.6)
for s,c,mk,lab in [('random','#0072B2','o','Random 5-fold'),('loso','#D55E00','s','Leave-one-state-out')]:
    g=R[s][R[s].model=='LR full (14)']; q=pd.qcut(g.p.rank(method='first'),6,labels=False); h=g.groupby(q)[['p','y']].mean()
    a.plot(h.p,h.y,marker=mk,color=c,ms=4,lw=1,label=lab)
a.set_xlabel('Mean predicted probability (sextile bins)'); a.set_ylabel('Observed share emerging'); a.set_xlim(0,.4); a.set_ylim(0,.4); a.legend(fontsize=6.5,frameon=False)
fig.tight_layout(); fig.savefig(F/'fig_calibration.png'); plt.close()
x=pd.read_csv(ROOT/'data/derived/district_model_table.csv'); g=pd.read_csv(OUT/'ranking_loso_full.csv')
y_all=labels(build(load()[0]),np.arange(len(x)))[0]
top=g.head(50); hit=set(x.censuscode.values[top.i[top.y==1]]); fp=set(x.censuscode.values[top.i[top.y==0]]); pos=set(x.censuscode.values[y_all==1])
r=shapefile.Reader(str(ROOT/'data/raw/2011_Dist'))
fig,a=plt.subplots(figsize=(3.45,3.7))
for sr in r.shapeRecords():
    code=int(sr.record['censuscode']); col='#0072B2' if code in hit else '#E69F00' if code in fp else '#CC3311' if code in pos else '#EEEEEE'
    pts=sr.shape.points; parts=list(sr.shape.parts)+[len(pts)]
    a.add_collection(PatchCollection([Polygon(pts[i:j],closed=True) for i,j in zip(parts[:-1],parts[1:])],facecolor=col,edgecolor='#999999',linewidth=.15))
a.autoscale_view(); a.set_aspect(1.08); a.axis('off')
from matplotlib.patches import Patch
a.legend(handles=[Patch(color=c,label=l) for c,l in [('#0072B2','Top 50, emerged'),('#E69F00','Top 50, did not'),('#CC3311','Emerged, not in top 50 (full-sample label)'),('#EEEEEE','All other districts')]],fontsize=6,frameon=False,loc='lower right')
fig.tight_layout(); fig.savefig(F/'fig_map.png'); plt.close()
print('top50 hits',int(top.y.sum()),'of',int(g.y.sum()),'eligible',len(g))
# pipeline overview counts
print('multi-parent',(x.n_children>1).sum())
