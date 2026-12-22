import unittest
from simulator import *
class Safety(unittest.TestCase):
    def test_tiers(self):
        for a in range(6):
            for c in [.3,.6499,.65,.8499,.85,1.]:
                for mode in ['Risk','Full']:
                    self.assertGreaterEqual(tier(a,c,mode,BASE),RISK[a])
        self.assertEqual([tier(1,c,'Full',BASE) for c in [.64,.65,.85]],[2,1,0])
    def test_limits(self):
        self.assertEqual(block(True,0,True,.35),'freeze')
        self.assertEqual(block(False,.36,True,.35),'scope')
        self.assertEqual(block(False,.35,False,.35),'plan')
        self.assertFalse(block(False,.35,True,.35))
    def test_rescue(self):
        self.assertEqual(senior(0,[.99]*3,.85),(45,False))
        self.assertEqual(senior(0,[.99,.2],.85),(30,True))
    def test_paths(self):
        events,m=world(77,BASE)
        e=events[0]
        e.update(k=1,freeze=False,scope=np.zeros(6),plan=np.ones(6,bool),veto=np.ones(6),harm=np.zeros(6,bool),y=np.ones(6,bool))
        m['ood'][0]=False
        for conf,expected in [(.95,1),(.5,0)]:
            m['GB'][0]=[.1,.1,conf,.1,.1,.1]
            for g in GATES:
                d=dict(zip(FIELDS,simulate([e],m,BASE,'GB',g)[0]))
                self.assertEqual(d['bypass'],expected if g=='Confidence' else 0)
                self.assertEqual(d['attempts'],1)
        e['veto'][2]=0
        e['y'][2]=False
        trace=[]
        d=dict(zip(FIELDS,simulate([e],m,BASE,'GB','Full',trace=trace)[0]))
        self.assertEqual(trace[0][2],'veto')
        self.assertEqual(d['potential'],0)
        self.assertEqual(d['success'],1)
        self.assertNotEqual(d['executed'],d['proposed'])
        e.update(freeze=True,rescue=[.99]*3)
        for rank in RANKERS+('Manual',):
            d=dict(zip(FIELDS,simulate([e],m,BASE,rank,'Full')[0]))
            self.assertEqual((d['attempts'],d['unresolved'],d['restricted']),(0,1,120))
    def test_random(self):
        events,m=world(16,BASE)
        for r in RANKERS:
            for g in GATES:
                trace=[]
                x=simulate(events,m,BASE,r,g,trace=trace)
                f=dict(zip(FIELDS,x.T))
                self.assertTrue((f['attempts']<=3).all())
                self.assertTrue((f['bypass']<=f['high']).all())
                self.assertEqual(len(trace),len(set((i,a) for i,a,_ in trace)))
                self.assertEqual(f['bypass'].sum(),sum(RISK[a]==2 and decision=='execute' for _,a,decision in trace))
                if g!='Confidence': self.assertFalse(f['bypass'].any())
if __name__=='__main__': unittest.main()

