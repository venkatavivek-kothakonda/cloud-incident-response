"""Paired topology check on the same 50 repeat seeds as the random graph."""
from run import *
# Provider dependencies transcribed from the public Online Boutique v0.10.3 manifest.
# https://raw.githubusercontent.com/GoogleCloudPlatform/microservices-demo/v0.10.3/release/kubernetes-manifests.yaml
DEPS={'frontend':'catalog currency cart recommendation shipping checkout ad',
      'checkout':'catalog shipping payment email currency cart',
      'recommendation':'catalog','cart':'redis'}

def boutique():
    nodes=sorted(set(DEPS)|set(' '.join(DEPS.values()).split()))
    assert len(nodes)==11
    counts=[]
    for node in nodes:
        affected={node}
        for _ in nodes:
            affected.update(u for u,v in DEPS.items() if affected.intersection(v.split()))
        counts.append(len(affected)/len(nodes))
    return np.array(counts)

def pair(seed):
    events,m=world(seed,BASE)
    reach=boutique()
    root=np.random.default_rng([seed,6]).integers(len(reach),size=len(events))
    for e,u in zip(events,root):
        e['scope']=reach[u]*np.array([.6,.25,.8,1.,1.,.35])
    return [dict(seed=seed,ranker=r,**summarize(simulate(events,m,BASE,r,'Full'))) for r in RANKERS+('Manual',)]

if __name__=='__main__':
    with ProcessPoolExecutor(4) as pool, open(OUT/'topology.csv','w',newline='') as file:
        for j,rows in enumerate(pool.map(pair,range(201,251))):
            if j==0:
                writer=csv.DictWriter(file,fieldnames=list(rows[0]))
                writer.writeheader()
            writer.writerows(rows)

