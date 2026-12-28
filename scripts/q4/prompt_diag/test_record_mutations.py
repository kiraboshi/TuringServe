"""Synthetic assignment, second-prime and incomplete record regressions."""
import json
import tempfile
import unittest
from pathlib import Path

from test_validate import build
from validate import validate


class Mutations(unittest.TestCase):
    def setUp(self):
        tmp=tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root=Path(tmp.name)
        build(self.root,'primed')

    def read(self,i=0):
        d=self.root/str(i)
        return (json.loads((d/'pending.json').read_bytes()),
                list(map(json.loads,(d/'private.jsonl').read_bytes().splitlines())),
                json.loads((d/'events.json').read_bytes()))

    def write(self,contents,i=0):
        d=self.root/str(i)
        pending,stream,events=contents
        (d/'pending.json').write_text(json.dumps(pending))
        (d/'private.jsonl').write_text(''.join(json.dumps(e)+'\n' for e in stream))
        (d/'events.json').write_text(json.dumps(events))

    def reject(self,change):
        original=self.read()
        a,s,e=self.read()
        change(a,s,e)
        self.write((a,s,e))
        try:
            with self.assertRaises((ValueError,KeyError)):
                validate(self.root,'primed','extra')
        finally:
            self.write(original)

    def test_coordinated_assignment_changes(self):
        for key,value in [('arm','B'),('block',1),('position',1),('hint',True),
                          ('design','null'),('extra_tier','extra')]:
            def change(a,s,e):
                a[key]=s[0][2][key]=value
            with self.subTest(key=key):self.reject(change)
        self.reject(lambda a,s,e:s.insert(1,s.pop(0)))
        self.reject(lambda a,s,e:s.insert(0,s[0]))
        self.reject(lambda a,s,e:s[0][2].update(arm='B'))
        self.reject(lambda a,s,e:a.update(arm='B'))

    def test_directory_swap(self):
        (self.root/'0').rename(self.root/'tmp')
        (self.root/'1').rename(self.root/'0')
        (self.root/'tmp').rename(self.root/'1')
        with self.assertRaisesRegex(ValueError,'assignment'):validate(self.root,'primed','extra')

    def test_missing_events_or_stamps(self):
        for kind in ('identity','guard','dispatch','row','before','after','release','cleanup'):
            for remove in (False,True):
                def change(a,s,e):
                    i=next(i for i,v in enumerate(s) if v[1]==kind)
                    if remove:s.pop(i)
                    else:s[i].pop(0)
                with self.subTest(kind=kind,remove=remove):self.reject(change)
        for kind in ('ready','post','cleanup','released','finished'):
            for remove in (False,True):
                def change(a,s,e):
                    i=next(i for i,v in enumerate(e) if v[0]==kind)
                    if remove:e.pop(i)
                    else:e[i].pop()
                with self.subTest(kind=kind,remove=remove):self.reject(change)
        for key in ('origin_s','launch_s','cleanup_s','clk_tck'):
            self.reject(lambda a,s,e:a.pop(key))
        for kind in ('before','after'):
            for key in ('begin_s','end_s','start_ticks'):
                def change(a,s,e):
                    a[kind].pop(key)
                    next(v for _,k,v in s if k==kind).pop(key)
                self.reject(change)

    def test_second_opener_in_both_copies(self):
        def mutate(fn):
            def change(a,s,e):
                row=a['rows'][3]
                fn(row)
                [item for item in s if item[1]=='row'][3][2]=row
            self.reject(change)
        for key in self.read()[0]['rows'][3]:
            with self.subTest(key=key):mutate(lambda row:row.pop(key))
        for field in ('timings','evidence'):
            for key in self.read()[0]['rows'][3][field]:
                with self.subTest(field=field,key=key):mutate(lambda row:row[field].pop(key))
        for key,n in [('events',3),('created',2)]:
            for i in range(n):mutate(lambda row:row['evidence'][key].pop(i))
        mutate(lambda row:row['timings'].update(cache_n=1))
        mutate(lambda row:row['timings'].update(prompt_ms='812.153'))
        mutate(lambda row:row['evidence'].update(cache=0))
        for value in (None,float('nan'),0):mutate(lambda row:row.update(end_s=value))

    def test_second_prime_supervisor_and_stream(self):
        def drop_post(a,s,e):
            e.pop([i for i,(k,_) in enumerate(e) if k=='post'][3])
        self.reject(drop_post)
        for offset in (0,1,2):
            def drop_event(a,s,e):
                idx=next(i for i,(_,k,v) in enumerate(s) if k=='row' and v['position']==3)
                s.pop(idx-offset)
            with self.subTest(offset=offset):self.reject(drop_event)

    def test_second_prime_marker_deletions(self):
        path=self.root/'0'/'server.log'
        lines=path.read_text().splitlines(True)
        for marker in ('forcing full prompt','erased invalidated','cached n_tokens = 0,',
                       'created context checkpoint 1','created context checkpoint 2'):
            remaining=[x for x in lines if 'task 4 | '+marker not in x]
            self.assertEqual(len(remaining),len(lines)-1)
            path.write_text(''.join(remaining))
            with self.subTest(marker=marker),self.assertRaisesRegex(ValueError,'ordered reset'):
                validate(self.root,'primed','extra')
