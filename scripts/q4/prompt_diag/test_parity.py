from parity import *
from collections import Counter
from itertools import permutations
from copy import deepcopy
import unittest

class Diagnostic(unittest.TestCase):
    def test_permutations(self):
        for order in permutations(PROBES):
            a,b=pair('null',order)
            self.assertEqual(a,b)
            self.assertFalse(any(r['cache'] or r['hint'] for r in a))
            x,y=pair('primed',order)

            for rows,target in ((x,570),(y,442)):
                self.assertEqual(rows[1]['events'],[['invalidate',29,0],['save',13,1],['save',target,2]])
                self.assertEqual(rows[2]['events'][:2],[['invalidate',13,0],['invalidate',target,0]])
                previous=rows[2]['events'][-1][1]
                self.assertEqual(rows[3]['events'],[['invalidate',previous,0],['save',13,1],['save',target,2]])
                self.assertEqual(rows[4]['events'][:2],[['invalidate',13,0],['invalidate',target,0]])
                self.assertEqual([r['request'] for r in rows[2::2]],[r['request'] for r in a[1:]])
                self.assertTrue(all(r['cache_n']==0 and not r['cache'] for r in rows[2::2]))
    def test_balance(self):
        for design in ('null','primed'):
            arms=list(schedule(design))
            self.assertEqual(len(arms),16)
            self.assertEqual(Counter((a['arm'],a['position']) for a in arms),Counter({(m,i):2 for m in 'AB' for i in range(4)}))
            for m in 'AB':
                orders=[a['order'] for a in arms if a['arm']==m]
                for i in range(2):
                    self.assertEqual(Counter(o[i] for o in orders),Counter({k:4 for k in PROBES}))
                self.assertEqual(Counter(p for o in orders for p in zip(o,o[1:])),Counter({p:4 for p in permutations(PROBES,2)}))
    def test_frozen_projection(self):
        from overhead import PIN
        raw=(ROOT/'predicted.json').read_bytes()
        self.assertEqual(hashlib.sha256(raw).hexdigest(),PIN)
        actual={d:list(schedule(d)) for d in ('null','primed')}
        self.assertEqual((json.dumps(actual,indent=2)+chr(10)).encode(),raw)
        off=CATALOG['opener']['body']
        self.assertEqual(CATALOG['opener_on']['body'],dict(off,shared_prefix_opener=True))

    def test_mutations(self):
        for d in ('null','primed'):
            for h in (False,True):
                rows=project(d,h)
                check(d,h,PROBES,rows)
                for i,r in enumerate(rows):
                    for key in r:
                        bad=deepcopy(rows)
                        bad[i][key]=[] if key=='events' else ('bad' if r[key] is None else None)
                        with self.assertRaises(ValueError):check(d,h,PROBES,bad)
                for bad in (rows[1:],rows+rows[:1],rows[::-1]):
                    with self.assertRaises(ValueError):check(d,h,PROBES,bad)
    def test_wrong_priming(self):
        a,b=pair('primed')
        for i in [1,2,3,4]:
            bad=deepcopy(b)
            bad[i]['events']=a[i]['events']
            with self.assertRaises(ValueError):check('primed',True,PROBES,bad)
        for order in (PROBES[:-1],PROBES[:1]+PROBES[:1]):
            with self.assertRaises(ValueError):pair('null',order)
    def test_complements(self):
        for d in ('null','primed'):
            arms=list(schedule(d))
            for block,pattern in enumerate(('ABBA','BAAB','ABAB','BABA')):
                group=arms[block*4:block*4+4]
                self.assertEqual(''.join(a['arm'] for a in group),pattern)
                for arm in group:
                    self.assertEqual(arm['order'],('unrelated','continue') if block<2 else ('continue','unrelated'))
                    self.assertEqual([r['prompt_n'] for r in arm['rows'] if r['kind'].startswith('truth_')], [570,596] if block<2 else [596,570])
            for pos in range(4):
                self.assertEqual(len({(a['arm'],a['order']) for a in arms if a['position']==pos}),4)
