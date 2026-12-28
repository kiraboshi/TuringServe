"""Synthetic evidence for the primed diagnostic only."""
import json
import tempfile
import unittest
from fractions import Fraction
from hashlib import sha256
from pathlib import Path
from unittest.mock import patch

from primed import analyze
from overhead import PIN
from test_validate import build
from test_counters import populate
from validate import both


def fixture(root,design,extra=False,slow=False,offset=0):
    root.mkdir()
    build(root,design,offset)
    for i in range(16):
        d=root/str(i)
        a=json.loads((d/'pending.json').read_bytes())
        b=a['arm']=='B'
        for name in ('pending.json','private.jsonl','server.log'):
            p=d/name
            s=p.read_text()
            if design=='primed' and extra:
                s=s.replace('"extra_tier": null','"extra_tier": "extra"')
            # Large changes to warmup and both openers must not enter the probe shifts.
            if design=='primed' and b:
                times=[950,900,808,870,792]
            else:
                times=[810 if slow and b else 800]*len(a['rows'])
            token='812.15' if name=='server.log' else '812.153'
            pieces=s.split(token)
            s=pieces[0]+''.join(str(t)+('.00' if name=='server.log' else '.000')+tail
                                for t,tail in zip(times,pieces[1:],strict=True))
            p.write_text(s)
    populate(root)


def reviews(root,design,tier):
    arms=[]
    for i in range(16):
        d=root/str(i)
        a=json.loads((d/'pending.json').read_bytes())
        arm={k:a[k] for k in ('run_id','design','block','position','arm','extra_tier','hint')}
        arm.update(pid=a['before']['pid'],start_ticks=a['before']['start_ticks'],
                   prompt_us=[int(r['timings']['prompt_ms']*1000) for r in a['rows']],
                   hashes={p.name:sha256(p.read_bytes()).hexdigest() for p in d.iterdir()},approved=True)
        arms.append(arm)
    args={}
    for role in ('audit','safety'):
        path=root.parent/(root.name+'-'+role)
        reviewer='synthetic-'+role
        raw=json.dumps(dict(role=role,reviewer=reviewer,design=design,tier=tier,
                            schedule_sha256=PIN,arms=arms)).encode()
        path.write_bytes(raw)
        args[role]=path
        args[role+'_pin']=(reviewer,sha256(raw).hexdigest())
    return args


class Primed(unittest.TestCase):
    def setUp(self):
        tmp=tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root=Path(tmp.name)/'primed'
        self.null=self.root.parent/'null'

    def instrumented(self,slow=False,offset=16):
        fixture(self.null,'null',slow=slow)
        fixture(self.root,'primed',True,offset=offset)
        return dict(extra_tier='extra',null_folder=self.null,
                    null_reviews=reviews(self.null,'null','extra'),
                    **reviews(self.root,'primed','extra'))

    def check_shifts(self,out):
        self.assertEqual(len(out['shifts']),16)
        self.assertEqual(len(out['by_hash']),2)
        for cell in out['by_hash'].values():
            self.assertEqual(cell,dict(AB=0,BA=0))
        for s in out['shifts']:
            self.assertIn(s['kind'],('truth_continue','truth_unrelated'))
            self.assertEqual(s['off_us'],800000)
            self.assertEqual(s['d'],Fraction(1 if s['probe_position']==1 else -1,100))
            self.assertEqual(s['delta_us'],8000 if s['probe_position']==1 else -8000)
        self.assertEqual([s['order'] for s in out['shifts'][::2]],['AB','BA','BA','AB','AB','AB','BA','BA'])
        self.assertFalse(set(out)&{'overhead_pass','study_pass','pilot','verdict'})

    def test_safety_only(self):
        fixture(self.root,'primed')
        out=analyze(self.root,**reviews(self.root,'primed','safety-only'))
        self.check_shifts(out)
        self.assertIsNone(out['null_review_pins'])
        self.assertTrue(all(not x['sample_pairs'] for x in out['counter_coverage']))

    def test_extra(self):
        args=self.instrumented()
        out=analyze(self.root,**args)
        self.check_shifts(out)
        self.assertEqual(out['null_review_pins']['audit_pin'],args['null_reviews']['audit_pin'])
        self.assertTrue(all(x['sample_pairs']==5 for x in out['counter_coverage']))
        self.assertTrue(all(int(x['on_run'][3:])>=16 for x in out['shifts']))

    def test_failed_null(self):
        with self.assertRaisesRegex(ValueError,'null tier failed'):
            analyze(self.root,**self.instrumented(slow=True))

    def test_missing_or_wrong_tier(self):
        args=self.instrumented()
        for key,value in [('null_reviews',None),('null_reviews',{'overhead_pass':True}),
                          ('extra_tier','different'),('audit_pin',None),('null_folder',None)]:
            with self.subTest(key=key),self.assertRaises(ValueError):
                analyze(self.root,**{**args,key:value})

    def test_cross_layer_reuse(self):
        with self.assertRaisesRegex(ValueError,'cross-layer run reuse'):
            analyze(self.root,**self.instrumented(offset=0))

    def test_second_prime_required(self):
        fixture(self.root,'primed')
        p=self.root/'1'/'server.log'
        p.write_text(p.read_text().replace('task 4 | forcing','task 4 | missing'))
        with self.assertRaisesRegex(ValueError,'ordered reset'):
            analyze(self.root,**reviews(self.root,'primed','safety-only'))

    def test_missing_extra_counter(self):
        args=self.instrumented()
        p=self.root/'0'/'private.jsonl'
        lines=p.read_text().splitlines()
        lines.pop(next(i for i,x in enumerate(lines) if json.loads(x)[1]=='counter'))
        p.write_text('\n'.join(lines)+'\n')
        args.update(reviews(self.root,'primed','extra'))
        with self.assertRaisesRegex(ValueError,'incomplete counter'):
            analyze(self.root,**args)

    def test_null_drift(self):
        args=self.instrumented()
        def change(*a):
            p=self.null/'0'/'events.json'
            p.write_bytes(p.read_bytes()+b' ')
            return both(*a)
        with patch('primed.both',side_effect=change),self.assertRaisesRegex(ValueError,'null evidence changed'):
            analyze(self.root,**args)

    def test_stale_primed_review(self):
        fixture(self.root,'primed')
        args=reviews(self.root,'primed','safety-only')
        p=self.root/'4'/'events.json'
        p.write_bytes(p.read_bytes()+b' ')
        with self.assertRaisesRegex(ValueError,'review mismatch'):
            analyze(self.root,**args)

    def test_mixed_primed_instrumentation(self):
        args=self.instrumented()
        for name in ('pending.json','private.jsonl'):
            path=self.root/'10'/name
            path.write_text(path.read_text().replace('"extra_tier": "extra"','"extra_tier": null'))
        args.update(reviews(self.root,'primed','extra'))
        with self.assertRaisesRegex(ValueError,'assignment'):
            analyze(self.root,**args)

    def test_consistent_identity_swap_invalidates_reviews(self):
        fixture(self.root,'primed')
        args=reviews(self.root,'primed','safety-only')
        for i in (0,1):
            for name in ('pending.json','private.jsonl'):
                path=self.root/str(i)/name
                path.write_text(path.read_text().replace(f'"run{i}"',f'"run{1-i}"')
                                .replace(f'"pid": {300+i}',f'"pid": {301-i}'))
        with self.assertRaisesRegex(ValueError,'review mismatch'):
            analyze(self.root,**args)
