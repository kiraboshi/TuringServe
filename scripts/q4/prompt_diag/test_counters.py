import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import counters as c
from test_validate import build


def populate(root):
    for d in root.iterdir():
        a=json.loads((d/'pending.json').read_bytes())
        if a['extra_tier'] is None:
            continue
        path=d/'private.jsonl'
        stream=list(map(json.loads,path.read_text().splitlines()))
        binding=dict(run_id=a['run_id'],pid=a['before']['pid'],start_ticks=a['before']['start_ticks'],
                     tier=a['extra_tier'],tid=777,thread_start_ticks=a['before']['start_ticks'],gpu_id=0)
        a['counter_assignment']=binding
        (d/'pending.json').write_text(json.dumps(a))
        stream.append([a['origin_s']-1,'counter_assignment',binding])
        for i,row in enumerate(a['rows']):
            for j,phase in enumerate(('pre','post')):
                t=(a['origin_s']+row['start_s'] if not j else a['origin_s']+row['end_s']+.1)
                finish=round(t*1e9)
                vals={k:10+i*2+j for k in c.UNITS}
                s=dict(run_id=a['run_id'],pid=a['before']['pid'],start_ticks=a['before']['start_ticks'],
                       tier=a['extra_tier'],position=i,request=row['request_sha256'],phase=phase,
                       clock='CLOCK_MONOTONIC',begin_ns=finish-1000,end_ns=finish,
                       tid=777,thread_start_ticks=a['before']['start_ticks'],gpu_id=0,cpu_id=i,
                       units=c.UNITS,values=vals)
                stream.append([t,'counter',s])
        stream.sort(key=lambda r:(r[0],r[1]!='counter'))
        path.write_text(''.join(json.dumps(x)+'\n' for x in stream))


class Counters(unittest.TestCase):
    def setUp(self):
        tmp=tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root=Path(tmp.name)
        build(self.root,'null')
        populate(self.root)
        self.arm=c.validate(self.root,'null','extra')[1]
        self.path=self.root/'1'/'private.jsonl'
        self.data=c.parse((self.path.parent/'pending.json').read_bytes())
        self.raw=self.path.read_bytes().splitlines()

    def change(self,mutate):
        stream=list(map(c.parse,self.raw))
        samples=[v for _,k,v in stream if k=='counter']
        mutate(samples)
        with self.assertRaises(ValueError):c.check_arm(self.arm,self.data,stream)

    def test_null_and_edges(self):
        result=c.collect_report(self.root,'null','extra')
        self.assertEqual(sum(len(a['samples']) for a in result),24)
        self.assertEqual(result[1]['samples'][1]['deltas'],dict.fromkeys(c.CUMULATIVE,1))
        self.assertEqual(result[0]['samples'],[])
        stream=list(map(c.parse,self.raw))
        samples=[v for _,k,v in stream if k=='counter']
        samples[0]['begin_ns']=145000000000
        samples[1]['begin_ns']=148000000000
        c.check_arm(self.arm,self.data,stream)

    def test_primed(self):
        with tempfile.TemporaryDirectory() as t:
            root=Path(t)
            build(root,'primed')
            for d in root.iterdir():
                for name in ('pending.json','private.jsonl'):
                    p=d/name
                    p.write_text(p.read_text().replace('"extra_tier": null','"extra_tier": "extra"'))
            populate(root)
            out=c.collect_report(root,'primed','extra','extra')
            self.assertEqual(sum(len(a['samples']) for a in out),80)

    def test_missing_duplicate_or_unexpected(self):
        for i,line in enumerate(self.raw):
            if c.parse(line)[1]!='counter':continue
            for n in (0,2):
                stream=list(map(c.parse,self.raw[:i]+[line]*n+self.raw[i+1:]))
                with self.assertRaises(ValueError):c.check_arm(self.arm,self.data,stream)
        with self.assertRaises(ValueError):
            c.check_arm(dict(self.arm,extra_tier=None),self.data,list(map(c.parse,self.raw)))

    def test_bindings(self):
        for k,v in dict(pid=302,start_ticks=1,tid=779,thread_start_ticks=1,gpu_id=1,
                        cpu_id=False,position=True,request='wrong',phase='pre',clock='wall',
                        tier='other',run_id='other').items():
            with self.subTest(k=k):self.change(lambda s:s[3].update({k:v}))

    def test_units_and_values(self):
        for k in c.UNITS:
            self.change(lambda s:s[1]['units'].update({k:'wrong'}))
            self.change(lambda s:s[1]['values'].pop(k))
            for value in (True,-1,1.5,None):
                self.change(lambda s:s[1]['values'].update({k:value}))
        for k in c.CUMULATIVE:self.change(lambda s:s[2]['values'].update({k:1}))
        self.change(lambda s:s[1]['values'].update(gpu_utilization=101))

    def test_outside_or_inverted(self):
        for i,k,v in [(0,'begin_ns',145000000000-1),(0,'end_ns',146000000001),
                      (1,'begin_ns',148000000000-1),(1,'end_ns',148100000001),
                      (2,'begin_ns',148100000000-1),(0,'begin_ns',146000000000)]:
            self.change(lambda s:s[i].update({k:v}))

    def test_drift(self):
        arms=c.validate(self.root,'null','extra')
        self.path.write_bytes(self.path.read_bytes()+b' ')
        with patch.object(c,'validate',return_value=arms),self.assertRaisesRegex(ValueError,'evidence drift'):
            c.collect_report(self.root,'null','extra')

    def test_coordinated_substitution(self):
        for changes in (dict(tid=779),dict(thread_start_ticks=self.arm['start_ticks']+1),dict(gpu_id=1)):
            with self.subTest(changes=changes):
                self.change(lambda samples:[s.update(changes) for s in samples])

    def test_leader_ticks(self):
        for delta in (0,1):
            stream=list(map(c.parse,self.raw))
            changes=dict(tid=self.arm['pid'],thread_start_ticks=self.arm['start_ticks']+delta)
            for _,k,v in stream:
                if k in ('counter','counter_assignment'):v.update(changes)
            self.data['counter_assignment'].update(changes)
            if delta:
                with self.assertRaisesRegex(ValueError,'invalid thread assignment'):
                    c.check_arm(self.arm,self.data,stream)
            else:
                self.assertEqual(len(c.check_arm(self.arm,self.data,stream)),3)

    def test_assignment_integrity(self):
        for variant in ('missing','duplicate','late','early','substitution','wrong_run','unrecorded'):
            stream=list(map(c.parse,self.raw))
            idx=next(i for i,r in enumerate(stream) if r[1]=='counter_assignment')
            pending=self.data.copy()
            if variant=='missing':stream.pop(idx)
            if variant=='duplicate':stream.insert(idx,stream[idx])
            if variant=='late':stream[idx][0]=self.data['origin_s']
            if variant=='early':stream.insert(1,stream.pop(idx))
            if variant=='substitution':
                for _,k,v in stream:
                    if k in ('counter','counter_assignment'):v['tid']=779
            if variant=='wrong_run':stream[idx][2]['run_id']='other'
            if variant=='unrecorded':pending.pop('counter_assignment')
            with self.subTest(variant=variant),self.assertRaises(ValueError):
                c.check_arm(self.arm,pending,stream)

    def test_both_assignment_records_bound_to_review(self):
        old=self.arm['hashes']
        for name in ('pending.json','private.jsonl'):
            p=self.path.parent/name
            p.write_text(p.read_text().replace('"tid": 777','"tid": 779'))
        changed=c.collect_report(self.root,'null','extra')[1]['hashes']
        self.assertEqual({k for k in old if old[k]!=changed[k]}, {'pending.json','private.jsonl'})
