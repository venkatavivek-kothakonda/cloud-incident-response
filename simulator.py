"""Paired AICS incident simulator. Every time is measured in minutes."""
import numpy as np
from sklearn.cluster import KMeans
from sklearn.ensemble import GradientBoostingClassifier

ACTIONS = ('restart', 'scale', 'rollback', 'isolate', 'failover', 'throttle')
RISK = [1,0,2,1,2,0]
DUR = [3,4,6,4,9,3]
HARM = [.06,.02,.06,.10,.22,.03]
PEN = [8,3,8,10,25,4]
SUCCESS = np.array([
 [.20,.90,.05,.05,.15,.55],
 [.10,.10,.92,.25,.05,.05],
 [.88,.30,.15,.05,.05,.05],
 [.05,.90,.05,.05,.05,.60],
 [.05,.05,.05,.85,.20,.35],
 [.15,.05,.88,.05,.05,.05],
 [.05,.05,.05,.35,.90,.05],
 [.10,.40,.30,.35,.20,.45]])
MU=np.random.default_rng(12345).normal(0,1.6,(8,6))
MU[7]=(MU[0]+MU[4])/2+.9
P1=np.array([.7,.3,.3,.3,.4,.3,.6,.6])
MIX=[.18,.14,.14,.14,.14,.13,.13]
BASE=dict(history=3000,novel=.10,noise=.9,approval=2.,skill=(.6,1.),harm=1.,
          auto=.85,notify=.65,latency=2.,parents=2,limit=.35,freeze=.03,
          catch=.40,senior=.85,eff=1.,duration=1.,diagnosis=20.)
CONDITIONS={
 'approval_1':dict(approval=1.), 'approval_4':dict(approval=4.),
 'skill_low':dict(skill=(.4,.8)), 'skill_high':dict(skill=(.8,1.)),
 'noise_low':dict(noise=.6), 'noise_high':dict(noise=1.3),
 'harm_half':dict(harm=.5), 'harm_double':dict(harm=2.),
 'novel_0':dict(novel=0.), 'novel_30':dict(novel=.30),
 'history_200':dict(history=200),'history_1000':dict(history=1000),
 'history_8000':dict(history=8000),'strict':dict(auto=.92,notify=.75),
 'loose':dict(auto=.8,notify=.55),'latency_x3':dict(latency=6.),
 'dense':dict(parents=4),'tight_scope':dict(limit=.15),
 'freeze_15':dict(freeze=.15),'weak_review':dict(catch=.10),
 'low_efficacy':dict(eff=.8),'slow_actions':dict(duration=1.5),
 'weak_senior':dict(senior=.55),'fast_manual':dict(diagnosis=8.)}
RANKERS=('Rule','GB','Beta','Q')
GATES=('Confidence','Risk','Full')

def features(rng,n,p,test=False):
    k=rng.choice(7,n,p=MIX)
    if test: k[rng.random(n)<p['novel']]=7
    c=np.clip(np.rint(rng.normal(3+1.6*np.isin(k,[0,4,6])+2.5*(k==7),1.8)),1,10)
    x=MU[k]+rng.normal(size=(n,6))*(p['noise']+.05*c[:,None])
    return k,c,x

def graph(rng,parents,n=40):
    # Node j consumes the services of uniformly chosen earlier nodes.
    children=[set() for _ in range(n)]
    for j in range(1,n):
        for u in rng.choice(j,min(j,parents),replace=False): children[u].add(j)
    for u in reversed(range(n)):
        for v in list(children[u]): children[u].update(children[v])
    return np.array([(1+len(c))/n for c in children])

def fit_q(z,k,rng,prob,p,nc):
    q=np.zeros((nc,64,6))
    for i,(cluster,kind) in enumerate(zip(z,k)):
        mask=0
        left=list(range(6))
        for step in range(3):
            row=q[cluster,mask]
            if rng.random()<max(.05,.3*.999**i):
                a=left[rng.integers(len(left))]
            else: a=max(left,key=row.__getitem__)
            left.remove(a)
            ok=rng.random()<prob[kind,a]
            reward=-DUR[a]*p['duration']+30*ok
            if not ok and rng.random()<HARM[a]*p['harm']: reward-=PEN[a]
            mask |= 1<<a
            if not ok and step<2: reward+=max(q[cluster,mask,left])
            row[a]+=.1*(reward-row[a])
            if ok: break
    return q

def train(seed,p,x,prob):
    rng=np.random.default_rng([seed,1])
    n=p['history']
    k,_,h=features(rng,n,p)
    a=rng.integers(6,size=n)
    y=rng.random(n)<prob[k,a]
    km=KMeans(16,n_init=3,random_state=seed).fit(h)
    z=km.labels_
    threshold=np.percentile(km.transform(h).min(1),97.5)
    d=km.transform(x)
    gb=GradientBoostingClassifier(n_estimators=60,max_depth=3,random_state=seed)
    gb.fit(np.column_stack([h,np.eye(6)[a]]),y)
    inputs=np.column_stack([x.repeat(6,axis=0),np.tile(np.eye(6),(len(x),1))])
    score=gb.predict_proba(inputs)[:,1].reshape(-1,6)
    rule=SUCCESS[np.argmin(((x[:,None,:3]-MU[None,:7,:3])**2).sum(2),axis=1)]
    kq,_,hq=features(np.random.default_rng([seed,2]),3000,p)
    zq=km.predict(hq)
    def counts(labels,nc):
        s=np.ones((nc,6))
        t=np.full((nc,6),2.)
        np.add.at(s,(labels,a),y)
        np.add.at(t,(labels,a),1)
        return s,t
    return dict(z=d.argmin(1),ood=d.min(1)>threshold,GB=score,Rule=rule,
        counts=counts(z,16),global_counts=counts(z*0,1),
        Q=fit_q(zq,kq,np.random.default_rng([seed,3]),prob,p,16),
        global_q=fit_q(zq*0,kq,np.random.default_rng([seed,3]),prob,p,1))

def tier(a,conf,mode,p):
    level=0 if conf>=p['auto'] else 1 if conf>=p['notify'] else 2
    return level if mode=='Confidence' else max(level,RISK[a])

def block(freeze,scope,plan,limit):
    if freeze: return 'freeze'
    if scope>limit: return 'scope'
    if not plan: return 'plan'
    return ''

def bypass(a,approved):
    return int(RISK[a]==2 and not approved)

def senior(times,draws,chance):
    for j,u in enumerate(draws):
        if u<chance: return times+15*(j+1),True
    return times+15*len(draws),False

def world(seed,p):
    rng=np.random.default_rng([seed,4])
    n=300
    k,c,x=features(rng,n,p,True)
    reach=graph(np.random.default_rng([seed,5]),p['parents'])
    roots=rng.integers(len(reach),size=n)
    scopes=reach[roots,None]*np.array([.6,.25,.8,1.,1.,.35])
    prob=SUCCESS*p['eff']
    y=rng.random((n,6))<prob[k]
    harm=(~y)&(rng.random((n,6))<np.array(HARM)*p['harm'])
    data=dict(k=k,c=c,p1=rng.random(n)<P1[k],scope=scopes,
        freeze=rng.random(n)<p['freeze'],plan=rng.random((n,6))>=.04,
        y=y,harm=harm,detect=rng.random((n,6))<.9,
        delay=rng.lognormal(np.log(p['approval']),.5,(n,6))+6*(rng.random((n,6))<.05),
        veto=rng.random((n,6)),skill=rng.uniform(*p['skill'],n),
        diagnosis=rng.lognormal(0,.45,(n,3)),choice=rng.random((n,3)),
        order=np.argsort(rng.random((n,6)),axis=1),sys=rng.lognormal(np.log(p['latency']),.3,n),
        wait=rng.lognormal(np.log(8),.4,n),rescue=rng.random((n,3)))
    return [dict(zip(data,values)) for values in zip(*data.values())],train(seed,p,x,prob)

def simulate(events,m,p,rank,gate,variant='',trace=None):
    global_only=variant=='no_context'
    s,t=[a.copy() for a in m['global_counts' if global_only else 'counts']]
    q=m['global_q' if global_only else 'Q']
    records=[]
    for i,e in enumerate(events):
        k=int(e['k'])
        z=0 if global_only else m['z'][i]
        manual=rank=='Manual'
        ood=bool(m['ood'][i])
        elapsed=0. if manual else e['sys']
        left=list(range(6))
        mask=0
        attempts=blocks=reviews=vetoes=harms=violations=auto=hand=exposure=0
        penalty=0.
        first=-1
        first_ok=False
        pred=-1
        score=-1.
        ok=False
        latency=elapsed
        diagnosed=-1
        while attempts<3 and left:
            human=manual
            a=-1
            conf=-1.
            if not manual:
                beta=s[z]/t[z]
                values=beta if rank=='Beta' else q[z,mask] if rank=='Q' else m[rank][i]
                a=max(left,key=values.__getitem__)
                conf=m['GB'][i,a] if rank=='GB' else beta[a]
                if variant=='softmax':
                    weights=np.exp((values[left]-values[a])/3)
                    conf=1./sum(weights)
                if pred<0: pred,score=a,conf
                human=ood or conf<.30
            if human:
                if not manual: hand=1
                med=(p['diagnosis'] if not attempts else 4.) if manual else 6.
                if diagnosed!=attempts:
                    diagnosed=attempts
                    elapsed+=e['diagnosis'][attempts]*(med+.8*e['c'])*(1.25-.45*e['skill'])
                if manual and not attempts: latency=elapsed
                good=e['choice'][attempts]<np.clip(e['skill']*(.88-.05*e['c']),.12,.92)
                a=max(left,key=SUCCESS[k].__getitem__) if good else int(next(v for v in e['order'] if v in left))
            left.remove(a)
            reason=block(e['freeze'],e['scope'][a],e['plan'][a],p['limit']) if gate=='Full' else ''
            if reason:
                blocks+=1
                if trace is not None: trace.append((i,a,reason))
                if reason=='freeze': break
                continue
            level=2 if human else tier(a,conf,gate,p)
            approved=human
            if not human and level:
                reviews+=1
                elapsed+=e['delay'][a] if level==2 else 1.
                weak=SUCCESS[k,a]*p['eff']<.5
                reject=(p['catch'] if level==2 else .15) if weak else .05
                if e['veto'][a]<reject:
                    vetoes+=1
                    if trace is not None: trace.append((i,a,'veto'))
                    continue
                approved=level==2
            violations+=bypass(a,approved)
            if gate!='Confidence': assert not bypass(a,approved)
            if gate=='Full': assert not block(e['freeze'],e['scope'][a],e['plan'][a],p['limit'])
            if trace is not None: trace.append((i,a,'approved' if approved else 'execute'))
            auto+=level==0
            exposure+=RISK[a]==2
            attempts+=1
            elapsed+=DUR[a]*p['duration']
            ok=bool(e['y'][a])
            if first<0: first,first_ok=a,ok
            if e['harm'][a]:
                harms+=1
                cost=PEN[a]*(1+e['scope'][a])
                if e['plan'][a] and e['detect'][a] and variant!='no_rollback': cost*=.3
                elapsed+=cost
                penalty+=cost
            if not human and variant!='no_feedback':
                s[z,a]+=ok
                t[z,a]+=1
            if ok: break
            mask|=1<<a
        esc=not ok
        if esc: elapsed,ok=senior(elapsed+e['wait'],e['rescue'],p['senior'])
        # Restricted time to resolution. Unresolved cases contribute the entire horizon.
        restricted=min(120.,elapsed) if ok else 120.
        records.append([k+1,e['c'],e['p1'],ood,pred,score,e['y'][pred] if pred>=0 else -1,
            first,first_ok,attempts,blocks,reviews,vetoes,violations,exposure,harms,penalty,
            auto,hand,esc,not ok,elapsed,restricted,not ok or elapsed>(30 if e['p1'] else 60),latency])
    return np.asarray(records,float)

FIELDS='scenario complexity p1 ood proposed confidence potential executed success attempts blocks reviews vetoes bypass high harm penalty automatic handoff escalation unresolved elapsed restricted breach latency'.split()

