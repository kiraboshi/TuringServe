"""Synthetic review records only. No live evidence or reviewer credentials."""
import json
import tempfile
import unittest
from fractions import Fraction
from hashlib import sha256
from pathlib import Path

from integrate import evaluate
from overhead import PIN
from test_validate import build
from test_counters import populate
from unittest.mock import patch
from counters import collect_report


class Integration(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.base = Path(temp.name)
        self.root = self.base / 'null'
        self.root.mkdir()
        build(self.root, 'null')
        populate(self.root)
        self.args = {}
        self.reviews = {}
        # Independent fixture oracle from the raw files, without using validate().
        arms = []
        for i in range(16):
            folder = self.root / str(i)
            pending = json.loads((folder / 'pending.json').read_bytes())
            arm = {k: pending[k] for k in ('run_id','design','block','position','arm','extra_tier','hint')}
            arm.update(pid=300+i, start_ticks=10110+4000*i, approved=True,
                       prompt_us=[812153]*3, hashes={p.name:sha256(p.read_bytes()).hexdigest()
                                                    for p in folder.iterdir()})
            arms.append(arm)
        for role in ('audit', 'safety'):
            self.reviews[role] = dict(role=role, reviewer='synthetic-'+role, tier='extra',
                                      design='null', schedule_sha256=PIN,
                                      arms=json.loads(json.dumps(arms)))
            self.write(role)

    def write(self, role):
        doc = self.reviews[role]
        path = self.base / role
        raw = json.dumps(doc).encode()
        path.write_bytes(raw)
        self.args[role] = path
        self.args[role+'_pin'] = ('synthetic-'+role, sha256(raw).hexdigest())

    def evaluate(self):
        return evaluate(self.root, 'extra', **self.args)

    def test_actual_denominators_and_directions(self):
        # B is second in 01 and first in 23. A one-microsecond change
        # survives even though the server's printed hundredths are identical.
        for index, pos, changed in ((1,1,812154),(2,2,812152)):
            d = self.root / str(index)
            for name in ('pending.json','private.jsonl'):
                path = d / name
                pieces = path.read_text().split('812.153')
                path.write_text('812.153'.join(pieces[:pos+1])+'812.'+str(changed%1000)
                                +'812.153'.join(pieces[pos+1:]))
                for role, doc in self.reviews.items():
                    arm = doc['arms'][index]
                    arm['hashes'][name] = sha256(path.read_bytes()).hexdigest()
                    arm['prompt_us'][pos] = changed
                    self.write(role)
        result = self.evaluate()
        self.assertTrue(result['overhead_pass'])
        self.assertEqual(len(result['shifts']),16)
        self.assertEqual([s['d'] for s in result['shifts']],
                         [Fraction(1,812153),0,0,Fraction(-1,812153)]+[0]*12)

    def test_untrusted_and_reused(self):
        for key, val in [('audit_pin',None), ('safety_pin',('synthetic-audit','0'*64)),
                         ('audit',self.args['safety']), ('safety_pin',('synthetic-safety','0'*64))]:
            with self.subTest(key=key),self.assertRaises(ValueError):
                evaluate(self.root,'extra',**{**self.args,key:val})
        self.args['audit'].write_bytes(self.args['audit'].read_bytes()+b' ')
        with self.assertRaises(ValueError):self.evaluate()

    def test_even_pinned_mismatches(self):
        for role in self.reviews:
            raw = json.dumps(self.reviews[role])
            for key,value in [('approved',False),('approved',1),('tier','other'),('role','other'),
                              ('reviewer','other'),('schedule_sha256','wrong'),('design','primed'),
                              ('run_id','run0'),('pid',999),('start_ticks',1),('hashes',{}),
                              ('prompt_us',[812153,812154,812153]),('extra_tier','mixed'),('block',False)]:
                doc = self.reviews[role] = json.loads(raw)
                (doc if key in doc else doc['arms'][1])[key] = value
                self.write(role)
                with self.subTest(role=role,key=key),self.assertRaises(ValueError):self.evaluate()
            doc = self.reviews[role] = json.loads(raw)
            doc['arms'].pop()
            self.write(role)
            with self.assertRaises(ValueError):self.evaluate()
            self.reviews[role] = json.loads(raw)
            self.write(role)

    def test_evidence_byte_drift(self):
        f = self.root/'5'/'events.json'
        f.write_bytes(f.read_bytes()+b' ')
        with self.assertRaisesRegex(ValueError,'review mismatch'):self.evaluate()

    def test_mixed_tiers_and_primed(self):
        for name in ('pending.json','private.jsonl'):
            p=self.root/'1'/name
            p.write_text(p.read_text().replace('"extra"','"other"'))
        with self.assertRaisesRegex(ValueError,'assignment'):self.evaluate()
        self.root=self.base/'primed'
        self.root.mkdir()
        build(self.root,'primed')
        with self.assertRaisesRegex(ValueError,'assignment'):self.evaluate()

    def test_reviewed_evidence_can_fail_gate(self):
        for i,arm in enumerate(self.reviews['audit']['arms']):
            if arm['arm'] != 'B':
                continue
            for name in ('pending.json','private.jsonl','server.log'):
                p = self.root/str(i)/name
                old,new = ('812.15','820.15') if name=='server.log' else ('812.153','820.153')
                p.write_text(p.read_text().replace(old,new))
                for doc in self.reviews.values():
                    doc['arms'][i]['hashes'][name]=sha256(p.read_bytes()).hexdigest()
                    doc['arms'][i]['prompt_us']=[820153]*3
        for role in self.reviews:
            self.write(role)
        result=self.evaluate()
        self.assertEqual(result['median'],Fraction(8000,812153))
        self.assertFalse(result['overhead_pass'])
        self.assertEqual(len(result['shifts']),16)
        self.assertEqual(result['counter_coverage'],[
            dict(run_id=a['run_id'],hashes=a['hashes'],sample_pairs=3 if a['arm']=='B' else 0)
            for a in self.reviews['audit']['arms']])

    def refresh_reviews(self, index, roles=('audit','safety')):
        for role in roles:
            arm=self.reviews[role]['arms'][index]
            for name in arm['hashes']:
                arm['hashes'][name]=sha256((self.root/str(index)/name).read_bytes()).hexdigest()
            self.write(role)

    def test_counter_coverage(self):
        out=self.evaluate()
        self.assertEqual(len(out['counter_coverage']),16)
        for record,arm in zip(out['counter_coverage'],self.reviews['audit']['arms'],strict=True):
            self.assertEqual(record,dict(run_id=arm['run_id'],hashes=arm['hashes'],
                                         sample_pairs=3 if arm['arm']=='B' else 0))

    def test_approved_invalid_counters(self):
        for variant in ('absent','missing','tier','tid','assignment','baseline'):
            i=0 if variant=='baseline' else 1
            path=self.root/str(i)/'private.jsonl'
            original=path.read_bytes()
            data=list(map(json.loads,original.splitlines()))
            j=next((j for j,x in enumerate(data) if x[1]=='counter'),None)
            if variant=='absent':data=[x for x in data if x[1]!='counter']
            if variant=='missing':data.pop(j)
            if variant=='tier':data[j][2]['tier']='different'
            if variant=='tid':data[j][2]['tid']+=1
            if variant=='assignment':data=[x for x in data if x[1]!='counter_assignment']
            if variant=='baseline':data.insert(1,[data[0][0],'counter',{}])
            path.write_text(''.join(json.dumps(x)+'\n' for x in data))
            self.refresh_reviews(i)
            with self.subTest(variant=variant),patch('integrate.score') as scorer:
                with self.assertRaises(ValueError):self.evaluate()
                scorer.assert_not_called()
            path.write_bytes(original)
            self.refresh_reviews(i)

    def test_one_stale_review_after_valid_counter_change(self):
        path=self.root/'1'/'private.jsonl'
        original=path.read_bytes()
        for role in ('audit','safety'):
            path.write_bytes(original.replace(b'"gpu_power": 10',b'"gpu_power": 11'))
            self.refresh_reviews(1,(role,))
            with self.assertRaisesRegex(ValueError,'review mismatch'):self.evaluate()
            path.write_bytes(original)
            self.refresh_reviews(1)

    def test_valid_change_between_validation_passes(self):
        def change(*args):
            path=self.root/'1'/'private.jsonl'
            path.write_bytes(path.read_bytes().replace(b'"gpu_power": 10',b'"gpu_power": 11'))
            return collect_report(*args)
        with patch('integrate.collect_report',side_effect=change),patch('integrate.score') as scorer:
            with self.assertRaisesRegex(ValueError,'differs from reviewed'):self.evaluate()
            scorer.assert_not_called()

    def test_reserved_tier_with_reissued_reviews(self):
        for doc in self.reviews.values():
            doc['tier']='safety-only'
        for i,arm in enumerate(self.reviews['audit']['arms']):
            if arm['arm']=='B':
                for name in ('pending.json','private.jsonl'):
                    path=self.root/str(i)/name
                    path.write_text(path.read_text().replace('"extra"','"safety-only"'))
                for doc in self.reviews.values():
                    doc['arms'][i]['extra_tier']='safety-only'
                self.refresh_reviews(i)
        with patch('integrate.score') as scorer:
            with self.assertRaisesRegex(ValueError,'reserved extra tier'):
                evaluate(self.root,'safety-only',**self.args)
            scorer.assert_not_called()
