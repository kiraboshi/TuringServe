"""Cross-comparison and second-opener regressions using synthetic records."""
import json
import tempfile
import unittest
from pathlib import Path

from test_validate import build
from validate import both, validate


class Boundaries(unittest.TestCase):
    def setUp(self):
        tmp=tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        root=Path(tmp.name)
        self.null=root/'null'
        self.primed=root/'primed'
        self.null.mkdir()
        self.primed.mkdir()
        build(self.null,'null')
        build(self.primed,'primed')

    def cross(self, distinct_pids):
        # Individually valid layers occupy identical time windows.
        for i in range(16):
            for name in ('pending.json','private.jsonl'):
                path=self.primed/str(i)/name
                text=path.read_text().replace(f'"run{i}"',f'"prime{i}"')
                if distinct_pids:
                    text=text.replace(f'"pid": {300+i}',f'"pid": {600+i}')
                path.write_text(text)
        for folder in (self.null,self.primed):
            self.assertEqual(len(validate(folder,folder.name,'extra')),16)
        reason='overlapping processes' if distinct_pids else 'cross-layer process reuse'
        with self.assertRaisesRegex(ValueError,reason):
            both(self.null,self.primed,'extra')

    def test_reused_process(self):
        self.cross(False)

    def test_overlapping_processes(self):
        self.cross(True)

    def test_omitted_second_task(self):
        path=self.primed/'0'/'server.log'
        lines=path.read_text().splitlines()
        path.write_text(''.join(x+'\n' for x in lines if '| task 4 |' not in x))
        with self.assertRaisesRegex(ValueError,'task count'):
            validate(self.primed,'primed','extra')

    def test_row_flags_both_copies(self):
        for folder,index in ((self.null,1),(self.primed,3)):
            pending=folder/'0'/'pending.json'
            stream=folder/'0'/'private.jsonl'
            raw=pending.read_bytes(),stream.read_bytes()
            for flag in ('hint','cache'):
                arm=json.loads(raw[0])
                events=list(map(json.loads,raw[1].splitlines()))
                row=arm['rows'][index]
                row[flag]=not row['evidence'][flag]
                saved=[e for e in events if e[1]=='row']
                saved[index][2]=row
                pending.write_text(json.dumps(arm))
                stream.write_text(''.join(json.dumps(e)+'\n' for e in events))
                with self.assertRaisesRegex(ValueError,'contradictory row '+flag):
                    validate(folder,folder.name,'extra')

    def test_second_prime_removed_from_all_streams(self):
        arm=self.primed/'0'
        pending=arm/'pending.json'
        data=json.loads(pending.read_bytes())
        data['rows'].pop(3)
        pending.write_text(json.dumps(data))
        stream=arm/'private.jsonl'
        events=list(map(json.loads,stream.read_bytes().splitlines()))
        i=next(i for i,(_,k,v) in enumerate(events) if k=='row' and v['position']==3)
        self.assertEqual([k for _,k,_ in events[i-2:i+1]],['guard','dispatch','row'])
        del events[i-2:i+1]
        stream.write_text(''.join(json.dumps(e)+'\n' for e in events))
        supervisor=arm/'events.json'
        marks=json.loads(supervisor.read_bytes())
        marks.pop([i for i,(k,_) in enumerate(marks) if k=='post'][3])
        supervisor.write_text(json.dumps(marks))
        log=arm/'server.log'
        log.write_text(''.join(line for line in log.read_text().splitlines(True) if '| task 4 |' not in line))
        with self.assertRaisesRegex(ValueError,'row binding'):
            validate(self.primed,'primed','extra')
