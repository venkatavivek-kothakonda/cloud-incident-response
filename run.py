"""Use python run.py --jobs 6 from any directory."""
import os
for name in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','VECLIB_MAXIMUM_THREADS'):
    os.environ[name]='1'
from pathlib import Path
import argparse, csv, gzip
from concurrent.futures import ProcessPoolExecutor
from simulator import *
ROOT=Path(__file__).resolve().parent
OUT=ROOT/'results'

def summarize(r):
    f=dict(zip(FIELDS,r.T))
    answer={name:v.mean() for name,v in f.items() if name not in ['proposed','executed','potential','confidence','scenario','elapsed','complexity','p1']}
    answer.update(median=np.median(f['restricted']),p95=np.percentile(f['restricted'],95),
        veto_any=(f['vetoes']>0).mean(),blocked_any=(f['blocks']>0).mean(),
        executed_any=(f['attempts']>0).mean(),late=(f['restricted']>=120).mean())
    if f['proposed'][0]>=0:
        pred=f['confidence']
        target=f['potential']
        bins=np.minimum((pred*10).astype(int),9)
        answer.update(brier=np.mean((pred-target)**2),ece=sum(abs((pred-target)[bins==j].sum()) for j in range(10))/len(r),
            match=(f['executed']==f['proposed']).mean(),proposal_success=target.mean())
    else: answer.update(brier='',ece='',match='',proposal_success='')
    return answer

def task(args):
    condition,seed=args
    p={**BASE,**CONDITIONS.get(condition,{})}
    events,m=world(seed,p)
    main=condition in ('main','repeat')
    policies=[('Manual','Full','')]+[(a,g,'') for a in RANKERS for g in GATES if main or g=='Full']
    if main: policies+=[('Q','Full',v) for v in ['no_rollback','no_feedback','softmax','no_context']]
    rows=[]
    records=[]
    for rank,gate,v in policies:
        r=simulate(events,m,p,rank,gate,v)
        rows.append(dict(condition=condition,seed=seed,ranker=rank,gate=gate,variant=v,**summarize(r)))
        if condition=='main': records.append(r)
    if records: np.savez_compressed(OUT/'incidents'/f'{seed:03d}.npz',records=np.array(records))
    return rows

if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--jobs',type=int,default=4)
    args=parser.parse_args()
    (OUT/'incidents').mkdir(exist_ok=True,parents=True)
    todo=[('main',i) for i in range(1,101)]+[('repeat',i) for i in range(201,251)]+[(c,i) for c in CONDITIONS for i in range(101,121)]
    with ProcessPoolExecutor(args.jobs) as pool,open(OUT/'runs.csv','w',newline='') as f:
        for j,rows in enumerate(pool.map(task,todo)):
            if j==0:
                writer=csv.DictWriter(f,fieldnames=list(rows[0]))
                writer.writeheader()
            writer.writerows(rows)
            if j%25==0: print(j+1,rows[0]['condition'],flush=True)
    print('Finished',len(todo))

