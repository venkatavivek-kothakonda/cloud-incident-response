"""Rebuild all numerical tables and plots from the run and incident records."""
from run import *
import pandas as pd
from scipy.stats import wilcoxon,rankdata
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter
FIG=ROOT/'figures'
TAB=ROOT/'tables'
for path in [FIG,TAB]: path.mkdir(exist_ok=True)
def save(df,name):
    df.to_csv(TAB/(name+'.csv'),index=False,float_format='%.10g')
def label(d):
    return d.ranker+'-'+d.gate+np.where(d.variant.fillna('')!='','-'+d.variant.fillna(''),'')
d=pd.read_csv(OUT/'runs.csv')
d['policy']=label(d)
assert len(d)==4950 and not d.duplicated(['condition','seed','policy']).any()
main=d[d.condition=='main'].copy()
rep=d[d.condition=='repeat'].copy()
top=pd.read_csv(OUT/'topology.csv')
top['policy']=top.ranker+'-Full'
assert len(top)==250
metrics=list(d.columns[5:-1])
def summary(data,key):
    ans=data.groupby(key,sort=False)[metrics].mean().reset_index()
    ans['sd_time']=data.groupby(key,sort=False).restricted.std().values
    return ans
desc=summary(main,'policy')
save(desc,'main')
save(summary(rep,'policy'),'repeat')
save(summary(top,'policy'),'boutique')
sens=summary(d[~d.condition.isin(['main','repeat'])],['condition','policy'])
save(sens,'sensitivity')
rng=np.random.default_rng(12411)
def paired(data,a,b,metric='restricted',family='time'):
    x=data.pivot(index='seed',columns='policy',values=metric)
    delta=(x[a]-x[b]).to_numpy()
    assert np.isfinite(delta).all()
    bs=delta[rng.integers(len(delta),size=(5000,len(delta)))].mean(axis=1)
    lo,hi=np.percentile(bs,[2.5,97.5])
    nz=np.round(delta,10)
    nz=nz[nz!=0]
    if len(nz):
        ranks=rankdata(abs(nz))
        w,p=wilcoxon(nz,alternative='two-sided',method='asymptotic')
        rb=(np.sign(nz)@ranks)/ranks.sum()
    else: w,p,rb=0,1,0
    return dict(family=family,metric=metric,a=a,b=b,n=len(delta),delta=delta.mean(),
        lo=lo,hi=hi,nonzero=len(nz),W=w,p=p,rb=rb)
pairs=[(r+'-'+g,r+'-'+h) for r in RANKERS for g,h in [('Risk','Confidence'),('Full','Risk')]]
pairs+=[('Q-Full',r+'-Full') for r in ['Beta','GB','Rule','Manual']]
rows=[paired(main,a,b) for a,b in pairs]
for v in ['no_rollback','no_feedback','softmax','no_context']:
    rows.append(paired(main,'Q-Full-'+v,'Q-Full',family='ablation'))
for data,f in [(rep,'repeat'),(top,'boutique')]:
    rows.append(paired(data,'Q-Full','Beta-Full',family=f))
for cond in CONDITIONS:
    rows.append(paired(d[d.condition==cond],'Q-Full','Beta-Full',family='stress'))
tests=pd.DataFrame(rows)
for group,frame in tests.groupby('family'):
    order=frame.sort_values('p')
    tests.loc[order.index,'holm']=np.minimum(1,np.maximum.accumulate(order.p.values*np.arange(len(order),0,-1)))
tests['condition']=['']*(len(tests)-len(CONDITIONS))+list(CONDITIONS)
save(tests,'paired')
ids=main[main.seed==1].policy.to_list()
raw=np.stack([np.load(OUT/'incidents'/f'{i:03d}.npz')['records'] for i in range(1,101)])
assert raw.shape==(100,17,300,len(FIELDS))
assert np.all(raw[:,:,:,0:4]==raw[:,0:1,:,0:4])
for j,pol in enumerate(ids):
    check=main[main.policy==pol].sort_values('seed')
    for f in ('restricted','bypass','success','escalation','unresolved','harm','breach'):
        assert np.allclose(raw[:,j,:,FIELDS.index(f)].mean(1),check[f])
    if '-Confidence' not in pol: assert not raw[:,j,:,FIELDS.index('bypass')].any()
    assert (raw[:,j,:,FIELDS.index('attempts')]<=3).all()
pd.DataFrame(dict(position=range(len(ids)),policy=ids)).to_csv(TAB/'axes.csv',index=False)
scen=[];cal=[];cx=[]
for j,pol in enumerate(ids):
    f=pd.DataFrame(raw[:,j].reshape(-1,len(FIELDS)),columns=FIELDS)
    for k,b in f.groupby('scenario'):
        scen.append(dict(policy=pol,scenario=int(k),n=len(b),**summarize(b.values)))
    for c,b in f.groupby('complexity'):
        cx.append(dict(policy=pol,complexity=int(c),n=len(b),**summarize(b.values)))
    if pol.startswith('Manual'): continue
    for b,g in f.groupby(np.minimum(9,(f.confidence*10).astype(int))):
        cal.append(dict(policy=pol,bin=b,n=len(g),pred=g.confidence.mean(),actual=g.potential.mean()))
scen=pd.DataFrame(scen);cal=pd.DataFrame(cal)
save(scen,'scenarios'); save(cal,'calibration');save(pd.DataFrame(cx),'complexity')
colors=['#33556c','#c05229','#00796c','#674996']
plt.rcParams.update({'font.size':9,'axes.spines.right':False,'axes.spines.top':False,
                     'font.family':'DejaVu Sans','axes.titleweight':'bold','axes.titlelocation':'left'})
def finish(fig,name):
    fig.tight_layout(pad=1.2)
    fig.savefig(FIG/(name+'.png'),dpi=400)
    fig.savefig(FIG/(name+'.pdf'))
    plt.close(fig)
fig,axes=plt.subplots(1,2,figsize=(7.1,3.05))
for ax,v,title,mult in zip(axes,['restricted','bypass'],['A   Restricted mean time (min)','B   Bypasses per 1,000 incidents'],[1,1000]):
    for j,r in enumerate(RANKERS):
        vals=[desc.set_index('policy').loc[r+'-'+g,v]*mult for g in GATES]
        ax.plot(range(3),vals,marker='os^D'[j],color=colors[j],label=r,lw=1.5,ms=5)
    ax.set_xticks(range(3),GATES);ax.set_title(title,fontsize=10);ax.grid(axis='y',alpha=.2)
axes[1].legend(frameon=False,fontsize=8)
finish(fig,'Fig1_gates')
fig,ax=plt.subplots(figsize=(7.1,3.25))
for j,r in enumerate(RANKERS):
    x=scen[scen.policy==r+'-Full']
    ax.plot(x.scenario,x.restricted,marker='os^D'[j],color=colors[j],label=r,lw=1.5)
ax.set_xticks(range(1,9),['S'+str(i) for i in range(1,9)])
ax.set_ylabel('Restricted mean time (min)')
ax.legend(ncol=4,frameon=False,loc='upper left');ax.grid(axis='y',alpha=.2)
finish(fig,'Fig2_scenarios')
fig,axes=plt.subplots(1,2,figsize=(7.1,3.2))
for ax in axes: ax.grid(alpha=.2)
axes[0].plot([0,1],[0,1],ls='--',color='0.5',lw=1)
for j,r in enumerate(RANKERS):
    x=cal[cal.policy==r+'-Full']
    x=x[x.n>=50]
    axes[0].plot(x.pred,x.actual,color=colors[j],label=r,marker='os^D'[j],ms=4)
    x=pd.DataFrame(cx); x=x[x.policy==r+'-Full']
    axes[1].plot(x.complexity,x.success*100,marker='os^D'[j],color=colors[j],ms=4)
axes[0].set(xlabel='Mean predicted probability',ylabel='Potential success frequency',xlim=(0,1),ylim=(0,1))
axes[0].legend(frameon=False,fontsize=7)
axes[1].set(xlabel='Complexity',ylabel='First execution success (%)',xticks=[1,3,5,7,9,10])
finish(fig,'Fig3_calibration')
fig,ax=plt.subplots(figsize=(7.1,5.6))
x=tests[tests.family=='stress'].sort_values('delta')
ax.axvline(0,ls='--',color='.4',lw=.9)
ax.errorbar(x.delta,range(len(x)),xerr=[x.delta-x.lo,x.hi-x.delta],fmt='o',ms=4,color=colors[2],capsize=2)
ax.set_yticks(range(len(x)),[s.replace('_',' ') for s in x.condition],fontsize=8)
ax.set_xlabel('Q minus Beta under full controls (min)')
ax.grid(axis='x',alpha=.2)
finish(fig,'Fig4_sensitivity')
print('Verified all main incident records and rebuilt tables and figures.')

