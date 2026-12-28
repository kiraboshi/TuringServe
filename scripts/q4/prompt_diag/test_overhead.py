import unittest,json
from overhead import frozen,score,F,unique

def sample():
    arms=frozen()
    for i,a in enumerate(arms):
        a.update(run_id=f'fixture-{i}',audit_ok=True,safety_ok=True,extra_tier='test' if a['arm']=='B' else None)
        for r in a['rows']:r['prompt_us']=1000000
    return dict(tier='test',arms=arms)

def add(data,delta,kind=None,order=None):
    arms=data['arms']
    for i in range(0,16,2):
        pair=arms[i:i+2]
        if order and pair[0]['arm']!=order[0]:continue
        extra=next(a for a in pair if a['arm']=='B')
        for r in extra['rows'][1:]:
            if not kind or r['kind']==kind:r['prompt_us']+=delta

X='truth_unrelated'
Y='truth_continue'
class Overhead(unittest.TestCase):
    def test_baseline(self):
        d=sample()
        for i,a in enumerate(d['arms']):
            a['rows'][0]['prompt_us']=i+1
            for r in a['rows'][1:]:r['prompt_us']*=1+i//2
        out=score(d)
        self.assertTrue(out['overhead_pass'])
        self.assertEqual([s['d'] for s in out['shifts']],[0]*16)
        self.assertEqual([s['order'] for s in out['shifts'][::2]],['AB','BA','BA','AB','AB','AB','BA','BA'])
    def test_exact(self):
        for sign in (-1,1):
            for n in (4999,5000,5001):
                d=sample();add(d,n*sign)
                self.assertEqual(score(d)['overhead_pass'],n<5000)
            for n in (20000,20001):
                d=sample();add(d,n*sign,X);add(d,-n*sign,Y)
                out=score(d)
                self.assertEqual(out['median'],0)
                self.assertEqual(len(out['consistent_veto']),2 if n>20000 else 0)
                self.assertEqual(len(out['flags']),16 if n>20000 else 0)
                self.assertEqual(out['overhead_pass'],n==20000)
    def test_opposite_and_isolated(self):
        d=sample();add(d,30000,X,'AB');add(d,-30000,X,'BA')
        self.assertTrue(score(d)['overhead_pass'])
        d=sample();d['arms'][1]['rows'][1]['prompt_us']=1100000
        out=score(d)
        self.assertTrue(out['overhead_pass'])
        self.assertEqual(len(out['flags']),1)
    def test_midpoint(self):
        d=sample();add(d,9998,X)
        self.assertEqual(score(d)['median'],F(4999,1000000))
        d=sample();add(d,30000,X)
        d['arms'][1]['rows'][1]['prompt_us']=1000000
        d['arms'][7]['rows'][1]['prompt_us']=1010000
        out=score(d)
        self.assertEqual(out['by_hash'][d['arms'][1]['rows'][1]['request']]['AB'],F(1,50))
        self.assertTrue(out['overhead_pass'])
    def test_completeness(self):
        for i in range(16):
            for j in range(3):
                d=sample();d['arms'][i]['rows'].pop(j)
                with self.assertRaises(ValueError):score(d)
            d=sample();d['arms'].pop(i)
            with self.assertRaises(ValueError):score(d)
    def test_invalid(self):
        for field,v in [('run_id','fixture-0'),('safety_ok',1),('audit_ok',False),('position',True),('extra_tier',None),('arm','A'),('block',False)]:
            d=sample();d['arms'][1][field]=v
            with self.assertRaises(ValueError):score(d)
        for k,v in [('prompt_us',0),('prompt_us',True),('prompt_us',1.0),('prompt_us',-1),('request','bad'),('cache_n',False),('prompt_n',571),('events',[])]:
            d=sample();d['arms'][1]['rows'][1][k]=v
            with self.assertRaises(ValueError):score(d)
        d=sample();d['arms'].reverse()
        with self.assertRaises(ValueError):score(d)
        with self.assertRaises(ValueError):json.loads('{"x":0,"x":1}',object_pairs_hook=unique)

    def test_variable_baselines_and_run_identity(self):
        data=sample()
        wanted=[]
        for pair,order in enumerate(('AB','BA','BA','AB','AB','AB','BA','BA')):
            a=2*pair+order.index('A')
            b=2*pair+order.index('B')
            for j in (1,2):
                base=(pair+1)*100000+j*100
                change=(pair+1)*j*(1 if pair%2 else -1)
                data['arms'][a]['rows'][j]['prompt_us']=base
                data['arms'][b]['rows'][j]['prompt_us']=base+change
                wanted.append((f'fixture-{a}',f'fixture-{b}',F(change,base)))
        out=score(data)
        self.assertEqual([(r['baseline_run'],r['extra_run'],r['d']) for r in out['shifts']],wanted)

    def test_reserved_tier_even_with_matching_assignments(self):
        data=sample()
        data['tier']='safety-only'
        for arm in data['arms']:
            if arm['arm']=='B':
                arm['extra_tier']='safety-only'
        with self.assertRaisesRegex(ValueError,'reserved extra tier'):
            score(data)
