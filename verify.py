"""Independent consistency checks and deterministic spot reruns."""
from run import *
from topology import pair, boutique

def verify():
    rows=list(csv.DictReader(open(OUT/'runs.csv')))
    assert len(rows)==4950
    assert len(set((r['condition'],r['seed'],r['ranker'],r['gate'],r['variant']) for r in rows))==4950
    assert len(boutique())==11
    assert len(FIELDS)==25
    for i in range(1,101):
        raw=np.load(OUT/'incidents'/f'{i:03d}.npz',allow_pickle=False)['records']
        assert raw.shape==(17,300,25)
        assert np.isfinite(raw).all()
        assert np.array_equal(raw[0,:,:4],raw[-1,:,:4])
        for j,x in enumerate(raw):
            f=dict(zip(FIELDS,x.T))
            assert np.array_equal(f['restricted'],np.where(f['unresolved'],120,np.minimum(f['elapsed'],120)))
            assert (f['bypass']<=f['high']).all()
            assert np.array_equal(f['executed']<0,f['attempts']==0)
            assert (f['attempts']<=3).all()
            assert np.array_equal(f['breach'],np.logical_or(f['unresolved'],f['elapsed']>np.where(f['p1'],30,60)))
            if j:
                same=f['executed']==f['proposed']
                assert np.array_equal(f['potential'][same],f['success'][same])
            if j not in (1,4,7,10): assert f['bypass'].sum()==0
    events,m=world(1,BASE)
    raw=np.load(OUT/'incidents'/'001.npz',allow_pickle=False)['records']
    for j,r in enumerate(rows[:17]):
        replay=simulate(events,m,BASE,r['ranker'],r['gate'],r['variant'])
        np.testing.assert_allclose(replay,raw[j],rtol=1e-10,atol=1e-12)
    orig=list(csv.DictReader(open(OUT/'topology.csv')))
    assert len(orig)==250
    for row,computed in zip(orig[:5],pair(201)):
        for k,v in computed.items():
            if k=='ranker' or v=='': assert row[k]==v
            else: assert np.isclose(float(row[k]),v)
    print('All incident files verified. Both deterministic seed replays passed.')
if __name__=='__main__':verify()

