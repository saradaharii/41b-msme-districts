import sys; sys.path.insert(0,'src')
from core import *
def test_thresholds_and_preprocessing_use_training_only():
    d,A=load(); x=build(d)
    name,tr,te,h=next(f for f in folds(x,A,'loso') if f[0]=='Bihar')
    y,el,th,_=labels(x,tr); z=x.copy()
    for c in ['d0','d1','g']+FULL[:1]+CENSUS: z.loc[te,c]=z.loc[te,c]*7+3
    y2,_,th2,_=labels(z,tr)
    assert th==th2 and (y[tr]==y2[tr]).all()
    l1=lag(x,A,h)[tr]; l2=lag(z,A,h)[tr]; assert np.allclose(l1,l2,equal_nan=True)
    x['log_nbr']=lag(x,A,h); z['log_nbr']=lag(z,A,h); tre=tr[el[tr]]
    a,_=fit(x[FULL].iloc[tre],y[tre],x.state.values[tre],'lr'); b,_=fit(z[FULL].iloc[tre],y2[tre],z.state.values[tre],'lr')
    for s,attr in [('imp','statistics_'),('win','lo_'),('sc','mean_'),('m','coef_')]:
        assert np.allclose(getattr(a.named_steps[s],attr),getattr(b.named_steps[s],attr))
def test_features_do_not_use_outcome_years():
    d,A=load(); x=build(d); e=d.copy()
    for c in e.columns:
        if c.endswith(('2324','2425','2526')): e[c]=e[c]*3+1
    z=build(e)
    for c in ['d0','early_growth','mfg_share']: assert np.allclose(x[c],z[c])
def test_buffer_removes_neighbours():
    d,A=load(); x=build(d)
    for n,tr,te,h in folds(x,A,'buf1'): assert not A[np.ix_(tr,te)].any()
